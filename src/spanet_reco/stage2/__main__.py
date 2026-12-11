"""Stage 2: a three-way event classifier (TTCB / TT2Q / TTBB) on the events that pass stage 1.

    python -m spanet_reco.stage2 smoke DATA --fold 0                a few batches, CPU or GPU
    python -m spanet_reco.stage2 train DATA RUN --fold 0 --seed 101
    python -m spanet_reco.stage2 finish DATA RUN                    choose the checkpoint and score again
    python -m spanet_reco.stage2 combine DATA RUN_FOLD_0 RUN_FOLD_1 the exam on all events

`train` runs a fixed number of batches on one half of the files (the fold). Every
`--validation-every` batches it evaluates the fold's validation part and saves the weights.
It stops cleanly at `--max-seconds` or on SIGUSR1; the same command, submitted again,
continues from `resume.pt`. When the last batch is done it chooses the checkpoint with the
lowest validation loss and scores every event of the other half with it (`scores.npz`).

`combine` takes the two runs of one seed, so that every event has a score from the network
that did not see its file, and writes the same table as the boosted-tree baseline.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from spanet_reco.c2.common import read_json, write_json

from . import exam
from .data import BalancedSampler, Stage2Data, derived_seed
from .layout import CLASSES, FORMAT, SOURCES
from .model import build_model

PURPOSE = "stage 2: TTCB / TT2Q / TTBB classifier after stage 1"
SELECTION = "lowest class-balanced loss on the validation part of the training half; earliest checkpoint on a tie"
LEARNING_RATE, WEIGHT_DECAY, CLIP_NORM = 3e-4, 2e-4, 1.0
MONITOR_KEPT = (0.1, 0.3, 0.5)
FIRST_LOOK = ("5", "10", "20", "25")


class Trainer:
    def __init__(self, data: Stage2Data, fold: int, seed: int, *, per_class: int, precision: str, device: str):
        self.data, self.fold, self.seed, self.device = data, fold, seed, torch.device(device)
        self.config = {
            "per_class": per_class, "precision": precision, "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY, "clip_norm": CLIP_NORM,
        }
        torch.manual_seed(derived_seed(seed, fold, "stage2-training") % (2**63))
        self.model = build_model(seed, fold).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        self.scaler = torch.cuda.amp.GradScaler(enabled=precision == "float16")
        self.sampler = BalancedSampler(data, fold, seed, per_class=per_class)
        self.labels = torch.arange(len(CLASSES)).repeat_interleave(per_class).to(self.device)
        self.weights = [torch.from_numpy(data.sources[source].labels["weight"]) for source in self.sampler.sources]
        self.attempts = self.updates = self.skipped_nonfinite = 0

    def step(self) -> dict:
        rows = self.sampler.next_batch()
        pieces = [self.data.inputs(source, r, self.device) for source, r in zip(self.sampler.sources, rows)]
        jets, mask, event = (torch.cat(piece) for piece in zip(*pieces))
        weight = torch.stack([w[torch.from_numpy(r)] for w, r in zip(self.weights, rows)]).to(self.device)
        self.model.train()
        with torch.autocast(
            device_type=self.device.type, dtype=torch.float16, enabled=self.config["precision"] == "float16"
        ):
            logits = self.model(jets, mask, event)
        logits = logits.float()
        losses = F.cross_entropy(logits, self.labels, reduction="none").double().view(len(CLASSES), -1)
        # Every class counts equally; inside a class the batch's loss is the weighted mean.
        class_loss = (weight * losses).sum(1) / weight.sum(1)
        loss = class_loss.mean()
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        parameters = [p for p in self.model.parameters() if p.grad is not None]
        finite = bool(torch.isfinite(loss)) and all(bool(torch.isfinite(p.grad).all()) for p in parameters)
        if not finite and not self.scaler.is_enabled():
            raise ValueError("Non-finite float32 loss or gradients; update refused")
        if finite:
            torch.nn.utils.clip_grad_norm_(parameters, CLIP_NORM, error_if_nonfinite=True)
        self.scaler.step(self.optimizer)  # skipped by the scaler when a gradient is not finite
        self.scaler.update()
        self.attempts += 1
        if finite:
            self.updates += 1
        else:
            self.skipped_nonfinite += 1
        correct = (logits.argmax(1) == self.labels).view(len(CLASSES), -1).double().mean(1)
        return {
            "batches": self.attempts, "updates": self.updates, "skipped_nonfinite": self.skipped_nonfinite,
            "loss": float(loss),
            "classes": {
                name: {"loss": float(class_loss[i]), "accuracy": float(correct[i]), "weight_sum": float(weight[i].sum())}
                for i, name in enumerate(CLASSES)
            },
        }

    def state_dict(self) -> dict:
        return {
            "format": FORMAT, "fold": self.fold, "seed": self.seed, "config": dict(self.config),
            "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(), "sampler": self.sampler.state_dict(),
            "attempts": self.attempts, "updates": self.updates, "skipped_nonfinite": self.skipped_nonfinite,
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        }

    def load_state_dict(self, state: dict) -> None:
        if state["format"] != FORMAT or (state["fold"], state["seed"]) != (self.fold, self.seed):
            raise ValueError("The checkpoint belongs to another run")
        if state["config"] != self.config:
            raise ValueError("Resume arguments differ from the saved run")
        self.model.load_state_dict(state["model"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        if self.scaler.is_enabled():
            # GradScaler creates its device tensors lazily (see training.engine).
            self.scaler.scale(torch.zeros((), device=self.device))
        self.sampler.load_state_dict(state["sampler"])
        self.attempts, self.updates = state["attempts"], state["updates"]
        self.skipped_nonfinite = state["skipped_nonfinite"]
        torch.set_rng_state(state["rng_cpu"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["rng_cuda"], self.device)


def save(path: Path, value: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(value, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@torch.no_grad()
def predict(model, data: Stage2Data, source: str, rows: np.ndarray, device, *, batch=16384) -> np.ndarray:
    """Log-probabilities [n, 3] in float32, computed without autocast."""
    training = model.training
    model.eval()
    out = np.empty((len(rows), len(CLASSES)), np.float32)
    for start in range(0, len(rows), batch):
        jets, mask, event = data.inputs(source, rows[start : start + batch], device)
        out[start : start + batch] = torch.log_softmax(model(jets, mask, event).float(), dim=-1).cpu().numpy()
    model.train(training)
    if not np.isfinite(out).all():
        raise ValueError(f"{source}: a prediction is not finite")
    return out


def validate(trainer: Trainer, *, max_rows=None) -> dict:
    """Loss and accuracy on the validation part, and what a cut on D leaves of the two backgrounds."""
    data, classes, d, weights = trainer.data, {}, [], []
    for index, source in enumerate(trainer.sampler.sources):
        rows = data.rows(source, "validation", trainer.fold)[:max_rows]
        log_p = predict(trainer.model, data, source, rows, trainer.device)
        w = data.sources[source].labels["weight"][rows]
        classes[CLASSES[index]] = {
            "events": int(len(rows)),
            "loss": float((w * -log_p[:, index].astype(np.float64)).sum() / w.sum()),
            "accuracy": float((w * (log_p.argmax(1) == index)).sum() / w.sum()),
        }
        d.append(exam.discriminant(log_p, data.shares))
        weights.append(w)
    kept = {}
    for share in MONITOR_KEPT:
        threshold = exam.threshold_at(d[0], weights[0], share)
        kept[f"{int(round(100 * share))}"] = {
            CLASSES[i]: float(weights[i][d[i] >= threshold].sum() / weights[i].sum()) for i in (1, 2)
        }
    return {
        "batches": trainer.attempts, "updates": trainer.updates, "passes": trainer.sampler.passes(),
        "loss": float(np.mean([c["loss"] for c in classes.values()])), "classes": classes,
        "background_kept_at_fake_ttcb_kept": kept,
    }


def definition(args, trainer: Trainer, data: Stage2Data) -> dict:
    return {
        "fold": args.fold, "seed": args.seed, "batches": args.batches, "validation_every": args.validation_every,
        "config": dict(trainer.config), "index_hash": data.index_hash, "purpose": PURPOSE, "selection": SELECTION,
        "classes": list(CLASSES), "training_sources": list(trainer.sampler.sources),
        "training_events": [int(len(pool)) for pool in trainer.sampler.pools],
        "validation_events": [int(len(data.rows(s, "validation", args.fold))) for s in trainer.sampler.sources],
        "parameters": int(sum(p.numel() for p in trainer.model.parameters())),
    }


def choose(run: Path) -> dict:
    rows = [read_json(path) for path in sorted(run.glob("validation-*.json"))]
    if not rows:
        raise ValueError("No evaluation has been written yet")
    return min(rows, key=lambda r: (r["loss"], r["batches"]))


def first_look(data: Stage2Data, log_p: dict, rows: dict) -> dict:
    """The exam on the half this run scored. Yields are those of that half, about half the sample."""
    labels = data.labels_for_exam()
    score = {s: np.full(len(labels[s]["kind"]), -np.inf, np.float32) for s in SOURCES}
    scored = {s: np.zeros(len(labels[s]["kind"]), bool) for s in SOURCES}
    for source in SOURCES:
        score[source][rows[source]] = exam.discriminant(log_p[source], data.shares)
        scored[source][rows[source]] = True
    return exam.table(labels, score, scored=scored)["at_target_kept"]


def finish(run: Path, data: Stage2Data, device) -> dict:
    """Choose the checkpoint, score the other half with it, and write scores.npz and summary.json."""
    record = read_json(run / "run.json")
    if record["index_hash"] != data.index_hash:
        raise ValueError("This run was trained on other data")
    chosen = choose(run)
    name = f"batch-{chosen['batches']:08d}"
    model = build_model(record["seed"], record["fold"]).to(device)
    model.load_state_dict(torch.load(run / f"{name}.pt", map_location=device)["model"], strict=True)
    started = time.monotonic()
    rows = {source: data.rows(source, "scored", record["fold"]) for source in SOURCES}
    log_p = {source: predict(model, data, source, rows[source], device) for source in SOURCES}
    arrays = {}
    for source in SOURCES:
        arrays[f"{source}/rows"], arrays[f"{source}/log_p"] = rows[source].astype(np.int32), log_p[source]
    tmp = run / f".scores.{os.getpid()}.tmp.npz"
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, run / "scores.npz")
    finally:
        tmp.unlink(missing_ok=True)
    look = first_look(data, log_p, rows)
    history = [read_json(path) for path in sorted(run.glob("validation-*.json"))]
    summary = {
        "run": record, "selection": SELECTION, "chosen": {"checkpoint": name, **chosen},
        "last": history[-1], "evaluations": len(history),
        "validation_loss": {str(r["batches"]): r["loss"] for r in history},
        "scored_events": {source: int(len(rows[source])) for source in SOURCES},
        "scoring_seconds": time.monotonic() - started,
        "first_look_on_the_scored_half": {
            k: {
                "background per target event": look[k]["background per target event"],
                **{s: look[k][s]["expected"] for s in (exam.TARGET, *exam.BACKGROUNDS)},
            }
            for k in FIRST_LOOK
        },
    }
    write_json(run / "summary.json", summary)
    return summary


def pick_device(args):
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda needs a GPU")
        torch.cuda.set_device(0)
        return "cuda:0"
    return "cpu"


def train(args):
    if args.batches % args.validation_every:
        raise ValueError("The batch budget must end on an evaluation")
    device = pick_device(args)
    if device == "cpu" and args.precision != "float32":
        raise ValueError("CPU runs use --precision float32")
    args.run.mkdir(parents=True, exist_ok=True)
    data = Stage2Data(args.data, hash_files=not args.skip_hash)
    trainer = Trainer(data, args.fold, args.seed, per_class=args.per_class, precision=args.precision, device=device)
    record = definition(args, trainer, data)
    resume = args.run / "resume.pt"
    if (args.run / "run.json").exists():
        if read_json(args.run / "run.json") != record:
            raise ValueError("This run folder belongs to a different run definition")
    elif any(args.run.iterdir()):
        raise ValueError("A run folder without run.json must be empty")
    else:
        write_json(args.run / "run.json", record)
    if resume.exists():
        # Loaded on the CPU: the saved random-number states must stay CPU tensors, and the
        # model and optimiser copy their own tensors to the device.
        trainer.load_state_dict(torch.load(resume, map_location="cpu"))
    stop = {"requested": False}
    for number in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(number, lambda *_: stop.update(requested=True))
    started = time.monotonic()
    print(
        f"fold {args.fold} seed {args.seed}: {'resuming at' if resume.exists() else 'starting at'} "
        f"batch {trainer.attempts} of {args.batches}; training events per class {record['training_events']}",
        flush=True,
    )
    allowance = max(20, args.batches // 100)
    while trainer.attempts < args.batches:
        report = trainer.step()
        with (args.run / "batches.jsonl").open("a") as file:
            file.write(json.dumps(report, sort_keys=True) + "\n")
        if trainer.skipped_nonfinite > allowance:
            raise RuntimeError("Too many non-finite batches; inspect the run")
        boundary = trainer.attempts % args.validation_every == 0
        if boundary:
            result = validate(trainer)
            write_json(args.run / f"validation-{trainer.attempts:08d}.json", result)
            save(args.run / f"batch-{trainer.attempts:08d}.pt", {"format": FORMAT, "batches": trainer.attempts, "model": trainer.model.state_dict()})
            save(resume, trainer.state_dict())
            kept = result["background_kept_at_fake_ttcb_kept"]["30"]
            print(
                f"batch {trainer.attempts}: validation loss {result['loss']:.4f}; at fake TTCB kept 30%: "
                f"TT2Q kept {kept['TT2Q']:.2e}, TTBB kept {kept['TTBB']:.2e}; {time.monotonic() - started:.0f} s",
                flush=True,
            )
        out_of_time = time.monotonic() - started > args.max_seconds
        if trainer.attempts < args.batches and (stop["requested"] or out_of_time):
            if not boundary:
                save(resume, trainer.state_dict())
            write_json(args.run / "state.json", {"state": "paused", "batches": trainer.attempts})
            print(f"PAUSED at batch {trainer.attempts} of {args.batches}: submit the same command again to continue", flush=True)
            return
    write_json(args.run / "state.json", {"state": "trained", "batches": trainer.attempts})
    summary = finish(args.run, data, device)
    write_json(args.run / "state.json", {"state": "complete", "batches": trainer.attempts})
    print("COMPLETE", json.dumps({"checkpoint": summary["chosen"]["checkpoint"], "validation_loss": summary["chosen"]["loss"],
                                  "first_look_on_the_scored_half": summary["first_look_on_the_scored_half"]}, sort_keys=True), flush=True)


def smoke(args):
    device = pick_device(args)
    precision = "float16" if device.startswith("cuda") else "float32"
    data = Stage2Data(args.data, hash_files=not args.skip_hash)
    trainer = Trainer(data, args.fold, args.seed, per_class=args.per_class, precision=precision, device=device)
    started = time.monotonic()
    reports = [trainer.step() for _ in range(args.batches)]
    seconds = (time.monotonic() - started) / max(args.batches, 1)
    finite = all(np.isfinite(r["loss"]) for r in reports)
    rows = {source: data.rows(source, "scored", args.fold)[: args.evaluation_rows] for source in SOURCES}
    log_p = {source: predict(trainer.model, data, source, rows[source], device) for source in SOURCES}
    result = {
        "fold": args.fold, "seed": args.seed, "device": device, "precision": precision,
        "parameters": int(sum(p.numel() for p in trainer.model.parameters())),
        "events": {name: s.rows for name, s in data.sources.items()},
        "training_events": [int(len(pool)) for pool in trainer.sampler.pools],
        "batches": trainer.attempts, "updates": trainer.updates, "skipped_nonfinite": trainer.skipped_nonfinite,
        "batch_losses": [r["loss"] for r in reports], "losses_finite": finite, "seconds_per_batch": seconds,
        "evaluation_rows": args.evaluation_rows, "validation": validate(trainer, max_rows=args.evaluation_rows),
        "scored_probability_sums": {s: float(np.exp(log_p[s].astype(np.float64)).sum(1).mean()) for s in SOURCES},
        "peak_memory_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    }
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    if not finite or trainer.updates != args.batches:
        raise SystemExit("Smoke test failed: a batch was skipped or a loss is not finite")


def combine(args):
    """The exam on all events: each event's score comes from the run that did not train on its file."""
    data = Stage2Data(args.data, hash_files=False, inputs=False)
    labels = data.labels_for_exam()
    records = [read_json(run / "run.json") for run in args.runs]
    if sorted(r["fold"] for r in records) != [0, 1] or len({r["seed"] for r in records}) != 1:
        raise ValueError("Give the two runs of one seed: fold 0 and fold 1")
    if any(r["index_hash"] != data.index_hash for r in records):
        raise ValueError("A run was trained on other data")
    score = {s: np.full(len(labels[s]["kind"]), np.nan, np.float32) for s in SOURCES}
    for run in args.runs:
        with np.load(run / "scores.npz") as scores:
            for source in SOURCES:
                rows = scores[f"{source}/rows"]
                if not np.isnan(score[source][rows]).all():
                    raise ValueError(f"{source}: an event is scored twice")
                score[source][rows] = exam.discriminant(scores[f"{source}/log_p"], data.shares)
    if any(np.isnan(score[s]).any() for s in SOURCES):
        raise ValueError("An event has no score")
    result = {
        "seed": records[0]["seed"], "runs": [str(run) for run in args.runs],
        "checkpoints": {str(r["fold"]): read_json(run / "summary.json")["chosen"]["checkpoint"] for r, run in zip(records, args.runs)},
        "background_shares_in_D": {"TT2Q": data.shares[0], "TTBB": data.shares[1]},
        **exam.table(labels, score),
    }
    output = args.output or args.runs[0].parent / f"combined-seed-{records[0]['seed']}.json"
    write_json(output, result)
    reference = read_json(args.reference)["at_target_kept"] if args.reference else None
    print(f"seed {result['seed']}: expected events at 109.82/fb; target kept = share of the real target TTCB above the cut")
    print("kept  target   TT2Q    TTBB   other  bkg/target" + ("   trees bkg/target" if reference else ""))
    for k, row in result["at_target_kept"].items():
        line = (f"{k:>3}%  {row[exam.TARGET]['expected']:6.1f}  {row['TT2Q, at most 2 b-hadron jets']['expected']:7.1f}  "
                f"{row['TTBB']['expected']:7.1f}  {row['other TTCB']['expected']:6.1f}  {row['background per target event']:9.2f}")
        if reference and k in reference:
            line += f"   {reference[k]['background per target event']:9.2f}"
        print(line)
    print(f"Wrote {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("smoke", "train"):
        run = commands.add_parser(name)
        run.add_argument("data", type=Path)
        if name == "train":
            run.add_argument("run", type=Path)
            run.add_argument("--batches", type=int, default=30000)
            run.add_argument("--validation-every", type=int, default=1000)
            run.add_argument("--max-seconds", type=float, default=12600)
            run.add_argument("--precision", choices=("float16", "float32"), default="float16")
            run.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        else:
            run.add_argument("--batches", type=int, default=3)
            run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
            run.add_argument("--evaluation-rows", type=int, default=4096)
            run.add_argument("--output", type=Path)
        run.add_argument("--fold", type=int, choices=(0, 1), required=True)
        run.add_argument("--seed", type=int, choices=(101, 202, 303), default=101)
        run.add_argument("--per-class", type=int, default=170, help="events of each class in a batch")
        run.add_argument("--skip-hash", action="store_true", help="do not re-hash the HDF5 files")
    again = commands.add_parser("finish")
    again.add_argument("data", type=Path)
    again.add_argument("run", type=Path)
    again.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    again.add_argument("--skip-hash", action="store_true")
    both = commands.add_parser("combine")
    both.add_argument("data", type=Path)
    both.add_argument("runs", type=Path, nargs=2)
    both.add_argument("--reference", type=Path, help="JSON with the trees' at_target_kept table, printed alongside")
    both.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "smoke":
        smoke(args)
    elif args.command == "train":
        train(args)
    elif args.command == "finish":
        device = pick_device(args)
        data = Stage2Data(args.data, hash_files=not args.skip_hash)
        print(json.dumps(finish(args.run, data, device)["first_look_on_the_scored_half"], indent=2, sort_keys=True))
    else:
        combine(args)


if __name__ == "__main__":
    main()
