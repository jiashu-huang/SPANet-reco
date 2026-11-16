"""Stage 1: assignment-only training on fake TTCB, evaluated on real biased TTCB.

    python -m spanet_reco.stage1 specification OUT.json            BRUX, C3 environment
    python -m spanet_reco.stage1 smoke DATA --version v1           a few batches, CPU or GPU
    python -m spanet_reco.stage1 train DATA RUN --version v1 --seed 101
    python -m spanet_reco.stage1 summarize RUN

`train` runs a fixed number of batches with no early stopping. Every
`--validation-every` batches it evaluates the fake hold-out and real biased
TTCB and saves a checkpoint. It stops cleanly at `--max-seconds` or on SIGUSR1;
the same command, submitted again, continues from the last checkpoint. The
model, loss, optimiser and checkpoint format are the unmodified Grand Network
ones (stage 0: reconstruction only, AdamW 3e-4).
"""

from __future__ import annotations

import argparse
import json
import resource
import signal
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from spanet_reco.c2.common import read_json, write_json
from spanet_reco.grand.schema import specification_from_c2, validate_specification
from spanet_reco.training.checkpoint import inspect_checkpoint, load_checkpoint, save_checkpoint
from spanet_reco.training.engine import Engine, RuntimeConfig, seed_everything, stage_model
from spanet_reco.training.sampling import derived_seed

from .data import EpochSampler, Stage1Data
from .evaluation import evaluate_set
from .layout import C2_DIR, EVALUATION_SETS, TRAIN_SET

OPTIONS = Path(__file__).resolve().parents[3] / "configs/grand-network/b0-native-joint.options.json"
PURPOSE = "stage 1: jet assignment on fake TTCB"
SELECTION = (
    "highest weighted full-assignment accuracy on the fake hold-out; earliest checkpoint on a tie"
)


def load_specification(args):
    if args.c2 is not None:
        return specification_from_c2(args.c2, OPTIONS)
    path = args.specification or args.data / "specification.json"
    specification = read_json(path)
    validate_specification(specification)
    return specification


def make_engine(args, device, precision, *, resume=None):
    specification = load_specification(args)
    data = Stage1Data(args.data, specification, args.version, hash_files=not args.skip_hash)
    sampler = EpochSampler(data, args.seed, effective_batch=args.effective_batch)
    config = RuntimeConfig(
        microbatch=args.microbatch, effective_batch=args.effective_batch, precision=precision
    )
    if resume is not None:
        header, _ = inspect_checkpoint(resume)
        if header["seed"] != args.seed or header["config"] != asdict(config) or header["stage"]:
            raise ValueError("Resume arguments differ from the saved run")
        engine, _ = load_checkpoint(resume, data, sampler, device=device)
    else:
        # Same order as the Grand Network runner: training stream first, then seeded initialisation.
        seed_everything(derived_seed(args.seed, 0, "training"))
        model = stage_model(specification, 0, args.seed)
        engine = Engine(model, data, sampler, 0, args.seed, config, device=device)
    return engine, data, sampler


def batch_record(report):
    return {
        "batches": report["attempts"],
        "updates": report["updates"],
        "skipped_nonfinite": report["skipped_nonfinite"],
        **{
            name: {key: values[key] for key in ("loss", "accuracy", "weight_sum")}
            for name, values in report["tasks"].items()
        },
    }


def validate(engine, data, sampler, device, *, max_rows=None):
    return {
        "batches": engine.attempts,
        "updates": engine.updates,
        "epochs": sampler.epochs(),
        "sets": {
            name: evaluate_set(engine.model, data, name, device=device, max_rows=max_rows)
            for name in EVALUATION_SETS
        },
    }


def latest_checkpoint(run: Path):
    best = None
    for directory in run.glob("*-[0-9]*"):
        if directory.name.split("-")[0] not in ("batch", "pause"):
            continue
        if not (directory / "manifest.json").exists():
            continue
        attempts = read_json(directory / "manifest.json")["ranks"][0]["attempts"]
        if best is None or attempts > best[0]:
            best = (attempts, directory)
    return best


def summarize(run: Path) -> dict:
    """Choose the checkpoint on the fake hold-out; report real biased TTCB there."""
    rows = [read_json(path) for path in sorted(run.glob("validation-*.json"))]
    if not rows:
        raise ValueError("No evaluation has been written yet")
    chosen = max(rows, key=lambda r: (r["sets"]["fake-holdout"]["accuracy"]["full_assignment"], -r["batches"]))

    def view(row):
        return {
            "batches": row["batches"],
            "checkpoint": f"batch-{row['batches']:08d}",
            **{
                name: {
                    "w_pair_accuracy": values["accuracy"]["w_pair"],
                    "full_assignment_accuracy": values["accuracy"]["full_assignment"],
                    "w_pair_accuracy_unweighted": values["accuracy_unweighted"]["w_pair"],
                    "full_assignment_accuracy_unweighted": values["accuracy_unweighted"][
                        "full_assignment"
                    ],
                    "events": values["events"],
                }
                for name, values in row["sets"].items()
            },
        }

    result = {
        "run": read_json(run / "run.json"),
        "selection": SELECTION,
        "evaluations": len(rows),
        "chosen": view(chosen),
        "last": view(rows[-1]),
    }
    write_json(run / "summary.json", result)
    return result


def train(args):
    if args.batches % args.validation_every:
        raise ValueError("The batch budget must end on an evaluation")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Training belongs on an Oscar GPU")
        torch.cuda.set_device(0)
        device = "cuda:0"
    elif args.precision != "float32":
        raise ValueError("CPU runs are software tests only and use --precision float32")
    else:
        device = "cpu"
    args.run.mkdir(parents=True, exist_ok=True)
    found = latest_checkpoint(args.run)
    engine, data, sampler = make_engine(
        args, device, args.precision, resume=None if found is None else found[1]
    )
    definition = {
        "version": args.version,
        "training_set": TRAIN_SET[args.version],
        "seed": args.seed,
        "batches": args.batches,
        "validation_every": args.validation_every,
        "config": asdict(engine.config),
        "index_hash": data.index_hash,
        "data_scope": data.scope,
        "events": {s.name: s.rows for s in data.sets},
        "selection": SELECTION,
        "purpose": PURPOSE,
    }
    if (args.run / "run.json").exists():
        if read_json(args.run / "run.json") != definition:
            raise ValueError("This run folder belongs to a different run definition")
    elif found is not None or any(args.run.iterdir()):
        raise ValueError("A run folder without run.json must be empty")
    else:
        write_json(args.run / "run.json", definition)
    stop = {"requested": False}
    for number in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(number, lambda *_: stop.update(requested=True))
    started = time.monotonic()
    print(
        f"{TRAIN_SET[args.version]} seed {args.seed}: "
        f"{'resuming at' if found else 'starting at'} batch {engine.attempts} of {args.batches}",
        flush=True,
    )
    allowance = max(20, args.batches // 100)
    while engine.attempts < args.batches:
        report = engine.update()
        with (args.run / "batches.jsonl").open("a") as file:
            file.write(json.dumps(batch_record(report), sort_keys=True) + "\n")
        if engine.skipped_nonfinite > allowance:
            raise RuntimeError("Too many non-finite batches; inspect the run")
        boundary = engine.attempts % args.validation_every == 0
        if boundary:
            result = validate(engine, data, sampler, device)
            write_json(args.run / f"validation-{engine.attempts:08d}.json", result)
            checkpoint = args.run / f"batch-{engine.attempts:08d}"
            if not checkpoint.exists():
                save_checkpoint(checkpoint, engine, purpose=PURPOSE)
            real, fake = (result["sets"][name]["accuracy"] for name in reversed(EVALUATION_SETS))
            print(
                f"batch {engine.attempts}: fake hold-out full {fake['full_assignment']:.4f}, "
                f"real TTCB W pair {real['w_pair']:.4f}, full {real['full_assignment']:.4f}, "
                f"{time.monotonic() - started:.0f} s",
                flush=True,
            )
        out_of_time = time.monotonic() - started > args.max_seconds
        if engine.attempts < args.batches and (stop["requested"] or out_of_time):
            if not boundary:
                save_checkpoint(
                    args.run / f"pause-{engine.attempts:08d}", engine, purpose=PURPOSE
                )
            write_json(args.run / "state.json", {"state": "paused", "batches": engine.attempts})
            print(
                f"PAUSED at batch {engine.attempts} of {args.batches}: "
                "submit the same command again to continue",
                flush=True,
            )
            return
    summary = summarize(args.run)
    write_json(args.run / "state.json", {"state": "complete", "batches": engine.attempts})
    print("COMPLETE", json.dumps(summary["chosen"], sort_keys=True), flush=True)


def smoke(args):
    device = args.device
    if device == "cuda":
        torch.cuda.set_device(0)
        device = "cuda:0"
    precision = "float16" if device.startswith("cuda") else "float32"
    engine, data, sampler = make_engine(args, device, precision)
    losses = []
    for _ in range(args.batches):
        report = engine.update()
        losses.append({name: values["loss"] for name, values in report["tasks"].items() if values["loss"] is not None})
    finite = all(np.isfinite(list(row.values())).all() and len(row) == 2 for row in losses)
    result = {
        "version": args.version,
        "training_set": TRAIN_SET[args.version],
        "device": device,
        "precision": precision,
        "data_scope": data.scope,
        "events": {s.name: s.rows for s in data.sets},
        "batches": engine.attempts,
        "updates": engine.updates,
        "skipped_nonfinite": engine.skipped_nonfinite,
        "batch_losses": losses,
        "losses_finite": finite,
        "evaluation_rows": args.evaluation_rows,
        "evaluation": validate(engine, data, sampler, device, max_rows=args.evaluation_rows),
        "peak_memory_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    }
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    if not finite or engine.updates != args.batches:
        raise SystemExit("Smoke test failed: a batch was skipped or a loss is not finite")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    spec = commands.add_parser("specification", help="write the model specification from C2")
    spec.add_argument("output", type=Path)
    spec.add_argument("--c2", type=Path, default=C2_DIR)
    for name in ("smoke", "train"):
        run = commands.add_parser(name)
        run.add_argument("data", type=Path)
        if name == "train":
            run.add_argument("run", type=Path)
            run.add_argument("--batches", type=int, default=30000)
            run.add_argument("--validation-every", type=int, default=1000)
            run.add_argument("--max-seconds", type=float, default=12600)
            run.add_argument("--precision", choices=("float16", "float32"), default="float16")
            run.add_argument(
                "--device", choices=("cuda", "cpu"), default="cuda", help="cpu: software test only"
            )
        else:
            run.add_argument("--batches", type=int, default=3)
            run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
            run.add_argument("--evaluation-rows", type=int, default=4096)
            run.add_argument("--output", type=Path)
        run.add_argument("--version", choices=tuple(TRAIN_SET), required=True)
        run.add_argument("--seed", type=int, choices=(101, 202, 303), default=101)
        run.add_argument("--microbatch", type=int, default=64)
        run.add_argument("--effective-batch", type=int, default=512)
        run.add_argument("--specification", type=Path, help="default: DATA/specification.json")
        run.add_argument("--c2", type=Path, help="build the specification from a C2 folder instead")
        run.add_argument("--skip-hash", action="store_true", help="do not re-hash the HDF5 files")
    summary = commands.add_parser("summarize")
    summary.add_argument("run", type=Path)
    args = parser.parse_args()
    if args.command == "specification":
        write_json(args.output, specification_from_c2(args.c2, OPTIONS))
        print(f"Wrote {args.output}")
    elif args.command == "smoke":
        smoke(args)
    elif args.command == "train":
        train(args)
    else:
        print(json.dumps(summarize(args.run), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
