"""Keep only the fully matched events of one nano-spanet-extract output.

An event is fully matched when every TARGETS/<particle>/MASK is true, that is,
all its assignments still point to written jets after the extractor's jet cuts.
Every per-event dataset under INPUTS, TARGETS, and META keeps the same rows, in
their original order, so META/source_file and META/source_entry still trace each
event. PROVENANCE and the file attributes are copied; num_events is updated and
PROVENANCE/event_selection records the selection and its counts.

The output is written under a temporary name and renamed once complete. An
existing output is never replaced. Runs with the extractor's Python (3.9).
"""

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np

EVENT_GROUPS = ("INPUTS", "TARGETS", "META")
# Rows read at a time: a multiple of the extractor's 4096-row chunks that bounds memory.
BLOCK_ROWS = 1 << 20


def keep_fully_matched(source_path, output_path):
    """Write the fully matched events of source_path to output_path; return the counts."""
    source_path, output_path = Path(source_path), Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")
    staging = output_path.with_name(f".{output_path.name}.tmp")
    with h5py.File(source_path, "r") as source:
        if not source.attrs.get("complete", False):
            raise ValueError(f"{source_path}: extraction is not marked complete")
        if source.attrs.get("target_mode") != "supervised" or not len(source["TARGETS"]):
            raise ValueError(f"{source_path}: expected supervised targets")
        n_events = int(source.attrs["num_events"])
        keep = np.logical_and.reduce(
            [source[f"TARGETS/{particle}/MASK"][:] for particle in source["TARGETS"]]
        )
        n_kept = int(np.count_nonzero(keep))

        names = []

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and name.split("/")[0] in EVENT_GROUPS:
                names.append(name)

        source.visititems(visit)
        try:
            with h5py.File(staging, "w") as output:
                for name in names:
                    data = source[name]
                    if data.shape[:1] != (n_events,):
                        raise ValueError(f"{source_path}: {name} does not have {n_events} rows")
                    copy = output.create_dataset(
                        name,
                        shape=(n_kept, *data.shape[1:]),
                        dtype=data.dtype,
                        chunks=data.chunks,
                        maxshape=(None, *data.shape[1:]),
                        compression=data.compression,
                        compression_opts=data.compression_opts,
                        shuffle=data.shuffle,
                    )
                    row = 0
                    for start in range(0, n_events, BLOCK_ROWS):
                        block = keep[start : start + BLOCK_ROWS]
                        count = int(np.count_nonzero(block))
                        if count:
                            copy[row : row + count] = data[start : start + BLOCK_ROWS][block]
                            row += count
                source.copy(source["PROVENANCE"], output, name="PROVENANCE")
                selection = {
                    "tool": "SPANet-reco/scripts/keep_fully_matched.py",
                    "selection": "fully matched: every TARGETS/<particle>/MASK is true",
                    "source": str(source_path.resolve()),
                    "source_events": n_events,
                    "events": n_kept,
                }
                output["PROVENANCE"].create_dataset(
                    "event_selection", data=json.dumps(selection), dtype=h5py.string_dtype()
                )
                for key, value in source.attrs.items():
                    output.attrs[key] = value
                output.attrs["num_events"] = n_kept
                output.attrs["num_events_before_selection"] = n_events
                output.attrs["event_selection"] = "fully matched"
            os.replace(staging, output_path)
        finally:
            staging.unlink(missing_ok=True)
    return {"output": str(output_path), "source_events": n_events, "fully_matched": n_kept}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="extracted HDF5 file")
    parser.add_argument("output", type=Path, help="new HDF5 file of fully matched events")
    args = parser.parse_args()
    print(json.dumps(keep_fully_matched(args.source, args.output), indent=2))


if __name__ == "__main__":
    main()
