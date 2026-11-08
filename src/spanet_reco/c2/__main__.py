"""BRUX dataset commands. No command in this module starts model training."""

import argparse
import json
import shutil
from pathlib import Path

from .common import read_json
from .manifest import freeze
from .pipeline import finalize, fit, run_shard, verify
from .workflow import prepare_workflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("freeze")
    p.add_argument("--c1", required=True)
    p.add_argument("--workspace", required=True)
    p.add_argument("--contract", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--files-per-shard", type=int, default=40)
    p.add_argument("--pilot-groups", type=int, default=0)
    p = subs.add_parser("worker")
    p.add_argument("directory")
    p.add_argument("phase", choices=("scan", "write"))
    p.add_argument("shard")
    p.add_argument("--chunk-size", type=int, default=20000)
    for name in ("fit", "finalize", "local", "workflow", "verify"):
        p = subs.add_parser(name)
        p.add_argument("directory")
    args = parser.parse_args()
    if args.command == "freeze":
        result = freeze(
            args.c1,
            args.workspace,
            args.contract,
            args.output,
            args.files_per_shard,
            args.pilot_groups,
        )
        # Durable workers use this immutable source copy, not a live checkout.
        source = Path(__file__).resolve().parent
        target = Path(args.output) / "code/spanet_reco/c2"
        shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(source.parent / "__init__.py", target.parent / "__init__.py")
        print(
            json.dumps(
                {
                    "files": len(result["files"]),
                    "shards": len(result["shards"]),
                    "scope": result["scope"],
                    "split_file_counts": result["split_file_counts"],
                }
            )
        )
    elif args.command == "worker":
        result = run_shard(args.directory, args.shard, args.phase, args.chunk_size)
        print(json.dumps({"shard": args.shard, "phase": args.phase, "counts": result["counts"]}))
    elif args.command == "fit":
        result = fit(args.directory)
        print(json.dumps({"fit_split": result["fit_split"], "sources": result["source_counts"]}))
    elif args.command == "finalize":
        result = finalize(args.directory)
        print(
            json.dumps(
                {"state": result["state"], "scope": result["scope"], "counts": result["counts"]}
            )
        )
    elif args.command == "workflow":
        print(prepare_workflow(args.directory))
    elif args.command == "verify":
        print(json.dumps(verify(args.directory)))
    else:
        manifest = read_json(Path(args.directory) / "manifest.json")
        if manifest["scope"] != "pilot":
            raise ValueError(
                "Local loop is reserved for bounded pilots; use Condor for the full build"
            )
        for phase in ("scan", "write"):
            for shard in manifest["shards"]:
                run_shard(args.directory, shard["id"], phase)
                print(phase, shard["id"], flush=True)
            if phase == "scan":
                fit(args.directory)
        print(json.dumps({"state": finalize(args.directory)["state"], "scope": "pilot"}))
        print(json.dumps(verify(args.directory)))


if __name__ == "__main__":
    main()
