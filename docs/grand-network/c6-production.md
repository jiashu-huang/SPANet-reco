# C6 — full B0 training and paired comparisons

Status: **production launched on Oscar on 2026-11-09**. Full training and the
paired comparisons are in progress. No C6 physics result yet.

The initial jobs are **8721280 / 101**, **8721281 / 202**, and **8721282 / 303**
(job / seed). All three seeds passed startup on L40S GPUs and began pretraining.
Later allocation IDs are recorded in each
seed's submission/segment ledger. The launch uses code commit `860cd24`, plan
`296068b51f60670e3a2c52ffe3b86a912e4bedf4ce6ea6217800228f62fdaa49`, and execution
manifest `10e4a7e47aa0ba97692cc3c7b12dff3a65a5bab45516a6a3d1f685142534d01e`.

All **38** relevant software checks passed, including exact synthetic native
restart, interrupted checkpoint publication, paired event streams, full-validation
aggregation and idempotent submission. The frozen 49,152-row validation cache and
runtime were verified again after transfer. See the
[machine-readable launch record](c6-validation-2026-11-09.json).

The first **1,000-batch trained checkpoints** from seeds 101 and 202 were copied
to BRUX and verified against their Oscar hashes, runtime, model specification,
sampler and selection state. Seed 101 had 1,000 optimizer updates; seed 202 had
999 after one safe AMP overflow skip. Full C6 training remains in progress.

C6 trains three new models, using seeds **101, 202, 303**. Each seed has its own
background pretraining and signal adaptation. Four comparison arms then start
from that seed's identical warmed weights. C3 architecture, C4 losses, C2 data
and the corrected sampling-v2 policy remain fixed.

## Rules frozen before training

| Stage | Exposure | Endpoint passed onward |
| --- | --- | --- |
| 0 — reconstruction | Fully matched TT2Q and TTBB, 50:50; at most 100,000 batches; stop after eight validation checks without improvement | Best mean TT2Q/TTBB full-assignment accuracy |
| 1 — signal adaptation | Fully matched TTCB, TT2Q and TTBB, equal exposure; stop at the first batch boundary covering the matched signal pool | Final checkpoint |
| 2 — event-head warmup | Frozen backbone and normalization; 2,000 batches, including unmatched events with valid classification labels | Final checkpoint, shared by all four arms |
| 3 — comparisons | Joint, classifier-only, frozen-classifier, reconstruction-only; **50,000 batches each** | Validation-selected checkpoint in each arm |

One batch means 512 events, accumulated in microbatches of 64 on one GPU.
The learning rates, weight decay, clipping and precision remain those in C4.
The budget unit is **attempted batches**, including skipped AMP optimizer steps.
This makes the stage-3 event sequence identical across the four arms of a seed.
Successful optimizer updates and skipped steps are reported separately. Too many
nonfinite steps or any completely unsupervised batch stops the run for review.

This freezes two refinements to C0's provisional schedule: stage-3 early stopping
is disabled to preserve equal event exposure; its best validation checkpoint is
still selected. Stages 1 and 2 pass their prescribed exposure endpoint onward,
without selecting a shorter adaptation or warmup. Stage 0 retains patience eight.

For this index, stage 1 is **4,938 batches**: 842,752 draws from each source's
matched pool. The matched signal pool contains 842,700 unique rows; the final
batch crosses its cycle boundary by 52 rows. All pool rows are visited before
cycling. These exposure counts are training proportions, not cross sections.

## Validation and selection

Before training, draw **16,384 validation events per source**, uniformly without
replacement, without selecting on truth. Use the same 49,152 recorded rows for
every seed and arm. Cache the observables and supervision separately from training
data, with hashes and physical row identities. This avoids repeatedly reading
sparse events from thousands of HDF5 blocks. Small synthetic fixtures use all
available validation rows when fewer exist.

Evaluate at initialization, every 1,000 attempted batches, and the final endpoint.
Stage 0 uses only the two background validation sources. Later stages report all
three. Selection uses the frozen C2 nonnegative learning weights within a source
and equal means across sources:

- Stage 0: maximize full-assignment accuracy, averaged over TT2Q and TTBB.
- Stage 3 joint and classifier controls: minimize W-decay cross entropy, averaged
  over TT2Q, TTCB and TTBB. Extra-b count performance is reported separately.
- Stage 3 reconstruction-only: maximize full-assignment accuracy across all three.
- Exact score ties retain the earliest checkpoint.

The W loss is a stable checkpoint-selection measure. It is **not** the C7
background-rejection acceptance test. The selected endpoints will receive a
separate full-validation evaluation; no test event is used in C6. C7 still needs
the accepted additional-b-jet categories, source overlap prescription, signed
yields, uncertainty and systematic studies. Generator-quark bins are not a
substitute for those jet categories. B1 remains deferred until B0 is measured.

After evaluating all selected checkpoints on full validation, designate the joint
seed with the lowest mean W-decay cross entropy as the B0 candidate for C7 (lowest
seed number breaks a tie). Keep all three paired seeds and every control. This
designation does not establish a joint-learning benefit or approve deployment.
Full-validation reports retain per-source learning-weight, absolute-nominal-weight
and unweighted metrics and both classification confusion matrices. Predictions
retain physical identities and signed weights for subsequent C7 analysis.

## Execution and recovery

Use a separate C6 checkout and output directory. Each seed runs on one Oscar GPU.
Record the runtime, source hashes, plan hash, hardware, Slurm job, parent checkpoint,
batch attempts, optimizer updates and sampler state. All four final arms share the
same stage-2 checkpoint hash. BRUX prepares data and runs synthetic software checks;
MC optimization runs only inside an Oscar GPU allocation.

Training checkpoints and their selection/early-stop state publish together.
An interrupted segment resumes its last committed state, including optimizer,
AMP scaler, sampler cursors and RNG. Failed attempts remain in the ledger.
Slurm continuation is submitted only after a successful saved segment. A failed
job stops its seed rather than creating an unbounded retry loop.

Each allocation requests one L40S, four CPU cores, 16 GiB memory and four hours.
The worker pauses after 3.5 hours, allowing time to save and submit its successor.
Slurm's advance warning requests the same graceful pause; cancellation saves when
possible and never creates a successor. A hash-bound submission ledger prevents
duplicate submissions. An uncertain scheduler response stops for reconciliation.

Checkpoints publish every validation interval and when pausing. Full validation
commits at most 32,768 rows at a time and resumes at the next uncommitted piece.
Keep all validation checkpoints and segment logs. All control streams carry a
cumulative hash of the actual event references consumed; the completion report
rejects unequal parent hashes, unequal exposure, or unequal event streams.

Oscar home holds the C6 checkout, monitor cache, checkpoint files and reports at
`/oscar/home/jhuan166/grand-network/c6-20261109`. The existing 314 C2 train/validation
shards and C4 index remain under
`/oscar/scratch/jhuan166/grand-network/c5-20261108`. Before C6, all 314 event files
were rechecked against their recorded SHA256 hashes: **51,790,427,799 bytes**, all
passed. The original C5 runs and damaged environment are preserved. C6 uses the
working, locked environment in Oscar home.

At the configured caps, validation checkpoints require roughly 20 GB across the
three seeds, plus interruption checkpoints, predictions and logs. Oscar home was
45.64 GB used against a 100 GB soft quota at preparation. Recheck usage during long
runs; exact full-validation output size depends on compression.

## Reproduce and inspect

The Python environment is the locked C3 environment already validated in C5.
Use `PYTHONPATH=src` from the C6 checkout. Preparation performs no optimization:

```bash
python -m spanet_reco.production prepare DATA INDEX SPECIFICATION OUTPUT_PLAN
```

An immutable `execution.json` records the absolute Oscar paths, environment,
resource request, code revision/archive and plan hash. The deployment record
preserves checksums for the transferred checkout and monitor cache. Submit each
seed once from Oscar; later segments are automatic:

```bash
python -m spanet_reco.production submit EXECUTION_JSON --seed 101
python -m spanet_reco.production submit EXECUTION_JSON --seed 202
python -m spanet_reco.production submit EXECUTION_JSON --seed 303
```

`runs/seed-SEED/segments/JOB.json` records job status and runtime;
`stage-N/current.json` points to the last committed model and selection state.
Each `snapshots/batch-*/state.json` records exposure, selection, parent hash and
event-stream hash. `validation/ARM/summary.json` records full-validation metrics.
`runs/summary.json` appears only after every arm and seed finishes. A training job
failure requires inspection before an explicit replacement submission; it is not
permission to change the frozen scientific rules.

The caps are substantial: the short C5 measurements imply several hundred GPU
hours for all three seeds at the caps, before validation and variable storage I/O.
Early stopping may shorten pretraining. Short-pilot throughput is not a completion
time guarantee. Record measured production cost and keep the shared pretraining
cost separate from each final comparison arm.
