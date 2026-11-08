# C3: build and check the baseline network

**C3 is complete, 2026-11-08.** The joint B0 model and all three controls passed
validation in the separate BRUX environment. No optimizer updates or training
jobs have been run. The C2 dataset remains unchanged.

C3 turns the agreed B0 architecture into working model code. C4 connects that
model to the full training data and loss calculation. C5 tests training on Oscar.
The versioned evidence is in [the C3 validation record](c3-validation-2026-11-08.json).

## Model and controls

The implementation uses SPANet's native embedding, three-layer shared encoder,
assignment branches and event heads at commit
`46c68051fbc6178b932b8eec562c792886769511`. It adds no candidate summaries or
classification inputs derived from assignment probabilities.

```mermaid
flowchart LR
    I[Up to 10 jets; lepton and MET; observable features and masks] --> E[Native shared SPANet encoder]
    E --> H[Hadronic top: b and unordered W pair]
    E --> L[Leptonic top: b]
    E --> W[W head: TT2Q or TTCB]
    E --> B[Extra-b head: 0, 1, 2, 3, at least 4]
    H --> D[Native greedy decoder: four distinct real jets]
    L --> D
```

The two classification heads share what the encoder learns from reconstruction.
Classification gradients do not pass through the assignment branches. The W
pair permits every distinct real jet pair, including b-like jets. An event with
W to cb remains TTCB regardless of its additional-b count.

| Model version | Active tasks | Parameters allowed to learn |
| --- | --- | --- |
| Joint B0 | Reconstruction and both classifications | Shared encoder, assignment branches and event heads |
| Reconstruction only | Reconstruction | Shared encoder and assignment branches; event heads absent |
| Classification only | Both classifications | Shared encoder and event heads; assignment branches retained but fixed and skipped |
| Frozen-backbone classifier | Both classifications | Event heads only |

The frozen control also keeps backbone dropout and normalization state fixed.
Unused native detector modules remain in the state dictionary for compatibility,
but are fixed in evaluation mode and never reported as reconstruction-quality
scores. All models use the same observable inputs.

`transfer_reconstruction` copies the complete reconstruction state into a model
with new event heads, without resetting those heads. `paired_controls` copies a
warmed joint model's weights and buffers into each comparison arm without
consuming its random-number stream. C3 checks these operations on untrained
models; C4 supplies the stage transitions and optimizer handling.

## Interfaces and saved models

Implementation: [`src/spanet_reco/grand`](../../src/spanet_reco/grand).
Contract: [`c3-model.json`](../../configs/grand-network/c3-model.json).

Model construction uses the C2 feature schema and declared class vocabulary.
It does not load event data or infer a head's size from the labels present in a
particular batch. The empty count bins 1 and 3 remain real output positions;
no examples are fabricated for them.

The inference interface accepts **already transformed and standardized C2
observables**: `Jets` has 36 channels and `Event` has 30, including feature-validity
bits. It accepts object masks, rejects extra input groups, and checks shapes,
finite values, binary feature validity, neutral missing values and at least four
real jets. It does not accept generator labels, weights or source identifiers.
Conversion from raw NanoAOD into these observables remains the processor/C2
responsibility; a packaged raw-input inference release is C8 work.

Saved artifacts contain model weights, the complete specification and C2
normalization, provenance hashes, mode and seed. Loading verifies file hashes,
the installed native and wrapper source, core package versions, and the complete
state dictionary before inference.
It requires no event HDF5 file or original C2 directory. The artifact hash is
returned with predictions. Outputs include branch log probabilities, distinct
hard indices and the two marginal classification probabilities; these are not
claimed to be calibrated physics probabilities.

C3 artifacts are explicitly marked **untrained**, with zero optimizer updates.
They are model reload checks, not resumable training checkpoints. C4/C5 must
save and test optimizer, scheduler, sampler, RNG and accumulation state for
training resume. Assignment branch computation is kept in float32; GPU mixed
precision remains an Oscar validation item.

## Correctness checks

[`check_c3_model.py`](../../scripts/check_c3_model.py) uses only training rows
from C2's certified bounded readback sample. The selected rows cover all three
sources, matched/unmatched events, jet multiplicities and observed count bins.
No validation/test model scores or physics performance metrics are examined.

The checks cover native state/forward parity, normalized probabilities, zero
probability for padding or repeated jets, W symmetry, jet permutations, padding
changes, finite gradients, control isolation, reconstruction transfer, paired
initialization, seeds 101/202/303, saved-model reloads, and damaged-artifact
rejection. Regression tests also reject invalid input types, nonbinary validity,
nonneutral missing values, changed head vocabulary and changed native source.

**Hard-decoder tie convention.** Native greedy decoding uses array position to
break exact score ties. Random initial models can give equal float32 scores to
different assignments. Reordering jets can then change the chosen hard indices
even when the probability distribution is equivariant. C3 preserves native
decoding and checks that every remapped choice follows a valid greedy path,
allowing a log-score tie tolerance of `2e-6`. A separate negative check rejects
a strictly lower-scoring alternative. This exception applies to ties; it does
not excuse collisions, padding, or a changed probability distribution.

The completed check used **207 training events**: 73 TT2Q, 67 TTCB and 67 TTBB.
It covered 4–10 jets, 87 fully matched events and 120 unmatched events. All 747
shared state tensors and native forward outputs agreed exactly; native hard
assignments also agreed. W symmetry and padding tests had zero discrepancy.
The largest permutation discrepancy was `1.20e-7`. Thirty hard hadronic choices
changed under permutation, all at exactly equal greedy scores; no leptonic
choice changed. All probability, gradient, transfer, seed and reload checks passed.

The existing repository suite passed **108 tests**. The separate C3 environment
passed **19 model regression tests**, with none skipped. The optional legacy
mass-loss model check was not run; it is not the B0 implementation.

## Environment and measurements

A separate environment is prepared at
`/isilon/export/home/jhuan166/Vcb/environments/grand-network-c3-20261108`. It uses a clean
native checkout at `external/SPANet-c3-46c6805`; the earlier checkout's local
progress-bar change is not imported. The original environment remains intact.
Rich is pinned to 13.9.4 as required by C0. Core versions are Python 3.11.9,
PyTorch 2.3.1, Lightning 2.4.0, NumPy 1.26.4 and h5py 3.13.0. Dependency checks
passed. The original environment still has Rich 15.0.0. The stopped, incomplete
copy from the first setup attempt was removed; its log remains as setup evidence.
This is a BRUX CPU validation, not a validated Oscar GPU environment.

| Model | Total parameters | Trainable parameters | CPU forward, 64 events | Forward/backward probe |
| --- | ---: | ---: | ---: | ---: |
| Joint B0 | 1,741,085 | 1,574,423 | 0.078 s | 0.323 s |
| Reconstruction only | 1,574,230 | 1,407,568 | 0.074 s | 0.250 s |
| Classification only | 1,741,085 | 560,023 | 0.021 s | 0.092 s |
| Frozen classifier | 1,741,085 | 166,855 | 0.021 s | 0.058 s |

These are medians of three repetitions with one CPU thread. Forward timings
exclude file loading and hard decoding. Backward probes include a small target
read and no optimizer step. Peak memory for the whole check process, including
the native reference and multiple models, was **1.01 GB**. None of these numbers
is an Oscar GPU estimate or a full-dataset training measurement.

## Reproduce and inspect

The exact environment is recorded in
[`c3-environment.conda.lock`](../../configs/grand-network/c3-environment.conda.lock)
and [`c3-environment.pip.txt`](../../configs/grand-network/c3-environment.pip.txt).
Create a fresh prefix from the Conda lock, apply the pip pins with `--no-deps`,
then install SPANet from a clean checkout of the pinned commit with
`pip install --no-deps --no-build-isolation -e <checkout>`. Keep the native source
and this repository at their recorded revisions. Do not install over an existing
analysis environment. The lock targets Linux x86-64; Oscar accelerator validation
remains C5 work.

From this repository, the completed runs were:

```bash
C3_PY=/isilon/export/home/jhuan166/Vcb/environments/grand-network-c3-20261108/bin/python
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/vcb-c3-mpl
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$C3_PY" -m pytest tests/test_grand_model.py -q
"$C3_PY" scripts/check_c3_model.py \
  /isilon/export/home/jhuan166/Vcb/SPANet-reco/data/datasets/c2-b0-20261107-v3 \
  outputs/c3-model-20261108-v1
```

Use a new output directory for a repetition; existing artifacts are never
overwritten. `outputs/c3-model-20261108-v1` contains the validation report,
an observable-only test file and four untrained model artifacts under `models/`.
`outputs/c3-environment` contains package inventories, setup logs and test evidence.

## C4 exit requirements

The next checkpoint must supply bounded full-dataset loading and sampling;
separate masks and nonnegative weighted reductions for the two assignments and
two classifications; differentiable empty-task behavior; correct accumulation
and distributed reduction; and tested stage/optimizer/resume handling. Native
event heads contain BatchNorm, so the training runtime must handle microbatch
size constraints explicitly. Keep protected splits and signed physics weights
intact. Do not run the upstream full-data loader, which would materialize more
than 105 GB of training inputs before its other allocations.
