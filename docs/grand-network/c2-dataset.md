# C2: prepare the common B0 dataset

C1 produced the selected events and their truth. **C2 turns those skims into
reproducible training, validation and test inputs. It does not train a network.**
Development and conversion run on BRUX; training remains on Oscar.

**C2 is complete for the November 7 production.** Full coverage and integrity,
independent C1 readback, and native SPANet loading passed. The subsequent
[C3 model checks](c3-model.md) and [C4 integration](c4-training.md) are also
complete. The C5 Oscar pilot is next; no MC training has started.

The [C2 contract](../../configs/grand-network/c2-dataset.json) supplements the
[C0 design](c0-specification.md). It uses the completed November 4 C1 campaign,
processor schema **2**, including total b-jet metadata. The earlier C0 schema-1
processor reference is historical. Four recovered TT2Q files retain their
separate processor revision in the new manifest.

## Fixed labels

| Target | Values | Meaning |
| --- | --- | --- |
| W decay | TT2Q, TTCB | Hadronic W flavor; TTCB with radiation remains TTCB. |
| Extra b quarks | **0, 1, 2, 3, ≥4** | Exact extra-quark count clipped at 4 for this classifier. |
| Assignment | Four retained jet indices | Top b jets and an unordered W pair; shared full-match mask. |

The user reaffirmed all five count bins on **November 7, 2026**. Empty observed
classes stay in the vocabulary. No examples are invented or labels shifted.
The exact count and its validity remain available separately. Unknown is `-1`,
with its own loss mask; it is never zero.

**Extra does not mean total.** The processor excludes the primary top-decay and
W-decay b lines. A semileptonic TTCB event has three decay b quarks but zero
extra b quarks in the absence of additional radiation. `RecoNBJets`,
`GenNBJets` and individual retained-jet b labels describe other quantities and
remain metadata. C1 observed no exact extra-quark counts of 1 or 3. Those bins
have no measured support in this production; retaining them does not create it.

## Workflow and gates

```mermaid
flowchart TD
    A[C1 complete: TT2Q, TTCB, TTBB] --> B[Pin files, hashes, schema and original MiniAOD lineage]
    B --> C[Freeze groups and 80/10/10 splits; record prior inspection]
    C --> D[Scan every event: identity, masks, targets, weights]
    D --> E{Counts and truth agree with C1?}
    E -->|yes| F[Fit feature scaling and learning-weight scales on train only]
    E -->|no| X[Stop and diagnose]
    F --> G[Write HDF5 shards with the same scaling in every split]
    G --> H[Check coverage and publish relative HDF5 views]
    H --> I[Verify all files and native SPANet loading]
    I --> J[C2 complete; C3 model checks next]
```

The implementation is isolated from the legacy two-source dataset builder.
It reads bounded chunks and writes separate source/split shards. Partial and
unmatched events remain available for classification. Both reconstruction
branches have the same full-match mask. All four indices must select distinct
real jets. Neither W slot vetoes b-like jets.

The feature allowlist contains 18 jet values and 15 event values, plus their
validity bits. Only `INPUTS` enters the network. Source IDs, truth, weights,
lineage and original jet indices are separate metadata. C1 already decoded
jet-charge `−997` as valid zero; C2 uses its saved values and masks.

## Splits and previous inspection

Original MiniAOD files are the identity unit. Connected lineage groups stay
together, including historical three-file aggregates. Their sorted LFNs and
the fixed seed determine a SHA-256 split: 80% train, 10% validation, 10% test in
expectation. These fractions describe groups, not exact event counts. Duplicate
or unresolved lineage stops the build; `(run, lumi, event)` alone is not a
globally unique MC key.

Rows retain their C1 ROOT order, which can reflect asynchronous processing.
Original source entries must be unique within each file, including across read
chunks; they need not be sorted. Both original entry and selected ROOT row are
saved, so all metadata and systematic-weight references stay aligned.

Both legacy dataset summaries and the October 13 benchmark splits are traced
through the original batch input lists. Previous training membership is recorded
but does not constrain a freshly initialized model. Earlier test inspection is
recorded independently. The C7 primary test subset excludes those recorded
test-exposed groups; the other test events remain available for explicitly
exploratory reports. This ledger is not a claim that every earlier human
inspection is known. No model outputs are examined to choose these splits.
The October 17 TTBB technical pilot is also recorded, with exact original LFNs
and its partial entry ranges. Those ten original files fall in the training
split under the frozen seed.

## Scaling and weights

Each observable uses an unweighted mean and population standard deviation over
valid **training** values. Jet statistics pool real slots. A constant or absent
training feature gets scale 1; absent support is recorded. Invalid entries are
zero after scaling. Validity bits stay binary. The generated SPANet event files
disable its automatic scaling and logarithms, preventing a second transform.

Signed `finalWeight`, `weight`, `weight_noxsec` and `single_weight_genweight`
are preserved. Every row checks `finalWeight = weight / global_np_nominal`,
using C1's all-input denominator. Learning weights are nonnegative:
`abs(finalWeight)` divided by its training mean within source and sampling
stratum. The strata are TTCB at any multiplicity, TT2Q+0, TT2Q+≥1,
TT2Q+unknown count, and unknown W. Missing or all-zero strata use scale 1 and
remain explicitly recorded. No event is removed for having zero weight.

This does not combine inclusive TT2Q and dedicated TTBB physics yields.
Additional-b-jet origin categories, the overlap prescription and DPS remain
later analysis decisions.

All systematic weights remain in immutable companion C1 ROOT files, referenced
by path, SHA-256 and selected row. Their source normalization files,
`WeightMetadata`, `PdfMetadata` and `Norm` remain authoritative. The shared HDF5
layout does not force the different PDF member counts into one array. Preserve
these references when exporting for physics evaluation.

## Running on BRUX

Use the repository's `spanet-reco` environment with this checkout on
`PYTHONPATH`. First freeze a bounded pilot with `--pilot-groups 1`:

```bash
python -m spanet_reco.c2 freeze --c1 C1_DIRECTORY --workspace VCB_DIRECTORY \
  --contract configs/grand-network/c2-dataset.json --output PILOT_DIRECTORY \
  --pilot-groups 1
python -m spanet_reco.c2 local PILOT_DIRECTORY
```

The pilot selects one complete lineage group per source and split. It is an
engineering check, not the production normalization. Once it passes, repeat
`freeze` without `--pilot-groups`, using a new output directory. The command
copies the builder into that directory. Workers use this frozen copy.

```bash
python -m spanet_reco.c2 workflow DATASET_DIRECTORY
condor_submit_dag -maxjobs 24 DATASET_DIRECTORY/condor/dataset.dag
python -m spanet_reco.c2 verify DATASET_DIRECTORY
```

The DAG first runs one 40-file scan as a batch-worker pilot. Only its success
releases the other scans, followed by a train-only fit, writes, finalization
and verification.
Failed jobs stop downstream publication. Successful workers can be resumed
using matching provenance; changed inputs or code require a new revision.
An abandoned lock requires checking that its worker has stopped before removal.

Outputs include `manifest.json`, `normalization.json`, `shards/`, source-specific
and combined split views, two SPANet event YAML files, `completion.json` and
`verification.json`. **Both completion and verification must pass for the full
scope before declaring C2 complete.** Native SPANet loading is checked on the
bounded pilot, without training.

After full verification, run the independent readback check in the builder
environment, then the consumer check in the pinned SPANet environment on a
BRUX host with Git available for the upstream revision check:

```bash
python scripts/check_c2_readback.py DATASET_DIRECTORY
# Switch to the pinned SPANet Python for this command.
python scripts/check_c2_spanet.py DATASET_DIRECTORY
```

The first command checks eight rows at the beginning, middle and end of every
shard. It compares every saved column with both published views and recalculates
features, masks, targets, identities and weights directly from the C1 rows,
without calling the builder's conversion functions. It produces
`readback-validation.json` and a small technical sample. The second command
loads that sample with native SPANet and opens all twelve full views with the
consumer's HDF5 library. Neither command evaluates model performance or trains
on held-out events. The sample is for software validation only.

## November 7 validation

The [validation record](c2-validation-2026-11-07.json) pins the checks and the
active production location. The local pilot processed 21 original files and
retained **127,911 selected events** across all three sources and all three
splits. Its native SPANet load check passed with 36 jet channels, 30 event
channels, two W classes and five extra-quark classes. The updated repository
suite passed **108 tests**; its optional legacy model test was skipped. The
24 C2 tests include out-of-order chunks, duplicate-entry rejection, and
deliberately corrupted readback features, large integer identities, labels,
masks and weights.

Both shards and virtual views explicitly use the HDF5 1.10 format bounds.
This allows the writer's HDF5 2.0 library and the pinned SPANet environment's
HDF5 1.14 library to exchange the files. A pilot must pass the actual reader,
not merely reopen its own output with the writer's library.

Full conversion and integrity verification passed for **13,737 original files**,
**6,085 disjoint lineage groups** and **347 shards**. The output is
`/isilon/export/home/jhuan166/Vcb/SPANet-reco/data/datasets/c2-b0-20261107-v3`.

| Source | Selected events retained | Full reconstruction truth |
| --- | ---: | ---: |
| TT2Q | 71,941,485 | 28,826,887 |
| TTCB | 2,779,586 | 1,000,604 |
| TTBB | 8,013,027 | 2,799,469 |
| **Total** | **82,734,098** | **32,626,960** |

| Split | Events | Full reconstruction truth |
| --- | ---: | ---: |
| Train | 67,556,458 | 26,643,461 |
| Validation | 7,436,765 | 2,931,594 |
| Test | 7,740,875 | 3,051,905 |

All selected events have valid W-decay labels. The **4,136 unknown extra-quark
counts** remain masked independently. The test split includes **7,068,803 events**
without recorded prior test inspection; use that flagged subset for the primary
C7 report. These are engineering coverage counts, not model-performance results.

The shards occupy **57.14 GB**; all twelve virtual views together add **8.57 MB**.
Condor DAG **7666128** finished all **697 nodes successfully**, with no failures
or rescue runs and at most 24 active jobs. `launch.json` pins the submitted files
and pilot evidence. The full `completion.json` and `verification.json` passed.
Independent readback passed for **8,328 rows from 1,042 original files**, covering
all **347 shards** and **twelve views**. It found no differences from C1. Native
SPANet loaded the sample with **36 jet channels, 30 event channels, two W
classes and five extra-quark classes**, preserved the assignment masks and
extra-b targets, and opened every production view. These checks are
recorded in `readback-validation.json` and `spanet-validation.json`.

Readback ran as **7666826**. Its subsequent native check stopped because the
compute worker lacked Git for revision verification. The same frozen native
checker and environment passed on the BRUX interactive host; the stopped job
was removed. No data were changed or rebuilt. `readback-launch.json` retains
that execution history. `checkpoint.json` binds the final C2 evidence and names
**C3** as the next checkpoint. No training has started.

## Consumption limits

Copy the whole dataset directory, including `shards/`. The views use relative
HDF5 virtual sources. **Run `verify` after transfer and before use**: HDF5 can
otherwise substitute fill values for a missing shard. The verifier checks hashes
and opens the virtual views. Completion evidence is not a substitute for this
check after moving data.

The pinned upstream SPANet loader materializes entire input arrays in memory.
C3 constructs models without loading event data. C4 now reads physical shards
through a bounded block cache and disk-backed sampling index; it avoids the
upstream full-array loader. C4 also implements the agreed independent loss masks
and per-task learning weights. GPU and I/O validation on Oscar remain C5 work.
Reconstruction-only stages omit classification heads. Joint stages require two
W classes and five extra-quark classes, even when some classes lack support.

The full training split contains **67,556,458 events**. Its 36 jet channels
across ten slots plus 30 event channels require **105.4 GB** as float32 values
alone. Masks, targets, weights and loading temporaries add to that. This is a
lower bound from array shapes, not a measured peak-memory requirement.
