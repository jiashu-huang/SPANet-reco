"""C4 preparation and an explicit bounded stage runner for the C5 Oscar pilot."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from spanet_reco.c2.common import write_json
from spanet_reco.grand.schema import specification_from_c2

from .checkpoint import checkpoint_model, inspect_checkpoint, load_checkpoint, save_checkpoint
from .data import PhysicalReader, build_index, load_index
from .engine import Engine, RuntimeConfig, seed_everything, stage_model
from .evaluation import evaluate
from .sampling import StageSampler, derived_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index")
    index.add_argument("dataset", type=Path)
    index.add_argument("output", type=Path)
    run = commands.add_parser("train")
    run.add_argument("dataset", type=Path)
    run.add_argument("index", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--stage", type=int, choices=range(4), required=True)
    run.add_argument("--seed", type=int, choices=(101, 202, 303), default=101)
    run.add_argument(
        "--control",
        choices=("joint", "reconstruction_only", "classifier_only", "frozen_classifier"),
        default="joint",
    )
    run.add_argument(
        "--updates",
        type=int,
        required=True,
        help="Explicit pilot update budget; no production default",
    )
    run.add_argument("--parent", type=Path)
    run.add_argument("--resume", type=Path)
    run.add_argument("--microbatch", type=int, default=64)
    run.add_argument("--effective-batch", type=int, default=512)
    run.add_argument("--precision", choices=("float16", "float32"), default="float16")
    run.add_argument("--checkpoint-every", type=int, default=1000)
    run.add_argument("--validation-every", type=int, default=1000)
    args = parser.parse_args()
    if args.command == "index":
        result = build_index(args.dataset, args.output)
        print(f"Complete index: {result['index_hash']}", flush=True)
        return
    if args.updates < 1 or args.checkpoint_every < 1 or args.validation_every < 1:
        parser.error("Update and reporting intervals must be positive")
    if args.parent and args.resume:
        parser.error("Choose parent stage transfer or exact resume")
    if not torch.cuda.is_available():
        raise RuntimeError("Training belongs on Oscar CUDA workers; BRUX runs software checks only")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = f"cuda:{local_rank}"
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if dist.is_initialized() else 0
    error = [None]
    if rank == 0:
        try:
            args.output.mkdir(parents=True, exist_ok=True)
            if any(args.output.iterdir()):
                raise FileExistsError("Use a fresh run directory, including for a resumed segment")
        except Exception as exc:
            error[0] = repr(exc)
    if dist.is_initialized():
        dist.broadcast_object_list(error, src=0)
    if error[0]:
        raise ValueError(error[0])
    index = load_index(args.index)
    # Paired model initialization stays identical; stochastic training has a
    # distinct reproducible stream on each rank and is checkpointed per rank.
    seed_everything(derived_seed(args.seed, rank, "training"))
    config = RuntimeConfig(
        microbatch=args.microbatch, effective_batch=args.effective_batch, precision=args.precision
    )
    sampler = StageSampler(
        args.index, index, args.stage, args.seed, effective_batch=args.effective_batch
    )
    if args.resume:
        header, spec = inspect_checkpoint(args.resume)
        if (
            header["stage"] != args.stage
            or header["seed"] != args.seed
            or header["config"] != vars(config)
        ):
            raise ValueError("Resume arguments differ from the saved run")
        expected = (
            "reconstruction_only"
            if args.stage < 2
            else "frozen_classifier"
            if args.stage == 2
            else args.control
        )
        if header["mode"] != expected:
            raise ValueError("Resume comparison arm differs from checkpoint")
        reader = PhysicalReader(args.dataset, index, spec)
        engine, _ = load_checkpoint(args.resume, reader, sampler, device=device)
    else:
        if args.stage > 0 and args.parent is None:
            parser.error("Later stages require the preceding stage checkpoint")
        parent_model, parent_record = None, None
        if args.parent:
            parent_model, parent_record = checkpoint_model(args.parent)
            if parent_record["stage"] != args.stage - 1 or parent_record["seed"] != args.seed:
                raise ValueError("Parent stage or paired seed mismatch")
            if parent_record["index_hash"] != index["index_hash"]:
                raise ValueError("Parent used a different data index")
            spec = parent_model.specification
        else:
            config_path = (
                Path(__file__).resolve().parents[3]
                / "configs/grand-network/b0-native-joint.options.json"
            )
            spec = specification_from_c2(args.dataset, config_path)
        model = stage_model(
            spec, args.stage, args.seed, previous=parent_model, control=args.control
        )
        reader = PhysicalReader(args.dataset, index, spec)
        engine = Engine(
            model,
            reader,
            sampler,
            args.stage,
            args.seed,
            config,
            device=device,
            parent=None if parent_record is None else parent_record["checkpoint_hash"],
        )
    if rank == 0:
        write_json(
            args.output / "run.json",
            {
                "arguments": {
                    k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                },
                "index_hash": index["index_hash"],
                "initial_sampler": sampler.state_dict(),
                "purpose": "C5 pilot; no automatic C6 production or physics model selection",
            },
        )
    if dist.is_initialized():
        dist.barrier()
    start = engine.updates
    cap = {0: 100000, 2: 2000, 3: 50000}.get(args.stage)
    if cap is not None and start + args.updates > cap:
        raise ValueError("Requested updates exceed the provisional C0 stage cap")
    attempts = 0
    while engine.updates - start < args.updates:
        if args.stage == 1 and sampler.adaptation_complete() and engine.pending is None:
            break
        previous_updates = engine.updates
        report = engine.update()
        attempts += 1
        if rank == 0:
            with (args.output / "updates.jsonl").open("a") as file:
                file.write(json.dumps(report, sort_keys=True) + "\n")
        if attempts > args.updates * 2 + 100:
            raise RuntimeError("Too many empty or nonfinite updates; inspect the run")
        if engine.updates > previous_updates and engine.updates % args.validation_every == 0:
            validation = evaluate(engine.model, reader, device=device, batch_size=config.microbatch)
            if rank == 0:
                write_json(args.output / f"validation-{engine.updates:08d}.json", validation)
        if engine.updates > previous_updates and engine.updates % args.checkpoint_every == 0:
            save_checkpoint(
                args.output / f"update-{engine.updates:08d}", engine, purpose="C5 Oscar pilot"
            )
    save_checkpoint(args.output / "final", engine, purpose="C5 Oscar pilot")
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
