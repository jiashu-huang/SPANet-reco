"""Prepare C6 on BRUX; run its frozen campaign inside Oscar GPU allocations."""

import argparse
import json
from pathlib import Path

from .campaign import run_seed, submit
from .plan import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    for name in ("dataset", "index", "specification", "output"):
        prep.add_argument(name, type=Path)
    run = commands.add_parser("run")
    run.add_argument("execution", type=Path)
    run.add_argument("--seed", type=int, choices=(101, 202, 303), required=True)
    run.add_argument("--chain", action="store_true")
    run.add_argument(
        "--max-batches",
        type=int,
        help="Bound this engineering segment; the frozen total budget is unchanged",
    )
    queue = commands.add_parser("submit")
    queue.add_argument("execution", type=Path)
    queue.add_argument("--seed", type=int, choices=(101, 202, 303), required=True)
    queue.add_argument("--after-job")
    args = parser.parse_args()
    if args.command == "prepare":
        plan = prepare(args.dataset, args.index, args.specification, args.output)
        print(
            json.dumps({"plan_hash": plan["plan_hash"], "stage1_batches": plan["stage1_batches"]})
        )
    elif args.command == "submit":
        print(json.dumps(submit(args.execution, args.seed, continuation=args.after_job)))
    else:
        if args.max_batches is not None and args.max_batches < 1:
            parser.error("Segment batch limit must be positive")
        print(
            json.dumps(
                run_seed(args.execution, args.seed, max_batches=args.max_batches, chain=args.chain)
            )
        )


if __name__ == "__main__":
    main()
