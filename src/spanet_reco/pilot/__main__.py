"""Prepare C5 on BRUX; execute explicitly bounded GPU experiments on Oscar."""

import argparse
import traceback
from pathlib import Path

from spanet_reco.c2.common import write_json
from spanet_reco.training.data import load_index

from .data import load_plan, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("dataset", type=Path)
    prep.add_argument("index", type=Path)
    prep.add_argument("specification", type=Path)
    prep.add_argument("output", type=Path)
    for name in ("checks", "overfit", "stages"):
        command = commands.add_parser(name)
        command.add_argument("dataset", type=Path)
        command.add_argument("index", type=Path)
        command.add_argument("plan", type=Path)
        command.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        plan = prepare(args.dataset, args.index, args.specification, args.output)
        print(plan["plan_hash"], flush=True)
        return
    import torch.distributed as dist

    from .checks import run_checks
    from .runtime import configure_gpu, evidence, overfit, rank_world, stages

    device = configure_gpu()
    rank, world = rank_world()
    error = [None]
    if rank == 0:
        try:
            args.output.mkdir(parents=True, exist_ok=False)
        except Exception as exc:
            error[0] = repr(exc)
    if world > 1:
        dist.broadcast_object_list(error, 0)
    if error[0]:
        raise ValueError(error[0])
    try:
        index = load_index(args.index)
        plan, spec = load_plan(args.plan, index)
        record = evidence(device, plan)
        write_json(args.output / f"runtime-rank-{rank:04d}.json", record)
        if args.command == "checks":
            result = run_checks(args.dataset, index, spec, plan, args.output, device)
        elif args.command == "overfit":
            result = overfit(args.dataset, index, spec, plan, args.output, device)
        else:
            result = stages(args.dataset, args.index, index, spec, plan, args.output, device)
        passed = result.get("passed", True)
        write_json(
            args.output / f"result-rank-{rank:04d}.json",
            {"state": "passed" if passed else "failed", "runtime": record, "result": result},
        )
        if not passed:
            raise RuntimeError("The tiny-set gate was not reached within its fixed budget")
    except Exception:
        write_json(
            args.output / f"failure-rank-{rank:04d}.json",
            {"state": "failed", "error": traceback.format_exc()},
        )
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
