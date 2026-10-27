# 2024 joint reconstruction and classification: C0

Version: `grand-network-v2`, 2026-10-27. This is the implementation contract,
not an implemented model or a training result. The training initialization and
verified inputs are recorded in [c0-evidence.json](c0-evidence.json). Numerical
defaults and acceptance criteria are in [c0-contract.json](c0-contract.json).
Changes to either require a versioned decision and an updated checkpoint record.

**Status: C0 complete; C1 is next.** The baseline plan is fresh reconstruction
pretraining on a mixture of 2024 TTBB and TTtoLNu2Q, using fully matched events.
The original Oscar-trained checkpoint is an optional historical comparison and
is not a prerequisite. Its search record remains historical evidence only.
The completed TTBB catalog and all 452 batch readback records pass the recorded
checks. No later data-production or training checkpoint has been executed.

Work is performed on BRUX; Oscar is reserved for training. C0 does not authorize
launching subsequent data-production or training stages.

## 1. Scope and physics labels

The first release reconstructs resolved, semileptonic ttbar candidates and
classifies their hadronic W decay and additional b activity. Use nominal 2024
TTtoLNuCB, inclusive TTtoLNu2Q, and the completed dedicated TTBB production.
Include charge-conjugate decays. Dataset names identify sources, never labels.

| Class | Required generator truth |
| --- | --- |
| `S` | Hadronic W daughters have absolute flavours `{4,5}`. Additional radiation does not change this label. |
| `B_b` | Both W daughters are non-b quarks, and at least one accepted additional b jet is present. |
| `B_0` | Both W daughters are non-b quarks, and no accepted additional b jet is present. |

Non-b includes charm: W -> cs belongs to a background class. Unknown additional
heavy flavour is an unknown label, not `B_0`. Other W modes or topologies are
outside the initial three-class domain; retain their provenance and report their
coverage. Dileptonic ttbar, single top, W+jets, and other analysis backgrounds
require a later explicit background class and validation before analysis use.

**R01 — Additional-b definition.** Use AK4 generator jets with pT > 25 GeV and
abs(eta) < 2.4, hadron-based b identification, and explicit exclusion of direct
top-decay and W-decay b jets. The intended reference is CMS
[GenHFHadronMatcher categorization](https://twiki.cern.ch/twiki/bin/view/CMSPublic/GenHFHadronMatcher).
The production's custom ancestry categories and the older geometric proxy are
not yet certified equivalent to that reference. C1 must compare definitions,
record ambiguities and coverage, and pin the implemented label producer. If
stored truth cannot support the definition, C1 fails that requirement and records
the missing information; do not silently substitute a proxy. Keep one-extra-b,
two-b-in-one-jet, and multiple-extra-b diagnostics even though the binary head
merges them.

## 2. Reconstruction and supervision

**R02 — Assignment.** Assign four distinct retained jets to `had_top/b`, the
unordered pair `had_top/{q1,q2}`, and `lep_top/b`. All real retained jets are
candidates, including b-like W daughters. The hadronic W and top four-vectors
are the sums of their assigned jets. The leptonic side contains its b jet,
observed lepton, and MET; no neutrino pz or complete leptonic-top four-vector is
claimed in this release.

**R03 — Full matching.** Supervise assignment only when the validated truth
matcher supplies four distinct real jets, all retained after selection and the
jet cap, with all matching-quality flags valid. Record the matcher code and
configuration, original-to-retained indices, and any ambiguity veto. C1 must
audit the existing matching algorithm before it becomes the common label source.
Unmatched, ambiguous, or truncated targets never become invented correct answers.
Malformed indices and duplicates are validation failures, not values to clip.

| Loss | Valid supervision |
| --- | --- |
| W-decay classification | Known W -> cb or known non-b W decay |
| Conditional additional-b classification | Known non-b W decay and known additional-b category |
| Assignment | Full matching under R03 |
| Reconstructability | Truth sufficient to determine whether R03 is satisfied |

**R04 — Independent masks.** Keep unmatched events for the classification losses
whose truth is known. Missing heavy-flavour truth masks only that head. Unknown
matching truth masks the quality loss; a known failure of full matching has
quality target zero. Full matching has quality target one. No truth or mask is
an inference input. This use of independent losses is supported by the pinned
[SPANet multitask example](https://github.com/Alexanders101/SPANet/blob/46c68051fbc6178b932b8eec562c792886769511/docs/TTH.md).
Both the dataset builder and trainer must retain partial events: changing
`partial_events` alone does not undo the current builder's full-match filter.

## 3. Inputs and provenance

**R05 — Common observable selection.** All sources must use one versioned 2024
processor, correction configuration, trigger/lepton selection, jet ID/cleaning,
and event-quality selection. At least four selected jets are required for this
resolved model. The current source skims used different processor revisions;
they cannot simply be concatenated as if their selection were identical.
C1 inventories branches and processing differences; C2 produces common inputs.

Retain up to 12 jets with corrected pT > 25 GeV and abs(eta) < 2.4, ordered by pT
for the cap. Preserve the source index; use it to break exact pT ties. Padding
has an explicit real-jet mask. C2 must read the NanoAOD jet collection: existing
ten-slot skims cannot recover a twelfth jet. Record selected multiplicity and
HT before the cap, plus overflow count, summed pT, and maximum valid B score.

**R06 — Features.** Fresh pretraining uses the planned common feature schema
from the start, with normalization fitted on the new training split:

- Per jet: PNet B, ParTPosvsNeg, UParT B, CvL, CvB; ParT positive/negative/zero
  scores; Qk(0.5) and Qk(1.0); lepton-charge times Qk and times
  (Ppositive - Pnegative).
- Event: lepton identity (electron/muon), full selected multiplicity and HT,
  and overflow summaries. Lepton charge, kinematics, and MET remain available.
- Kinematics use pT, mass, eta, sin(phi), cos(phi); positive-valued channels
  use log1p where declared in the common feature mapping.

Expose tag/charge features on every retained jet. Every potentially missing
measurement has a validity bit. Missing values use a neutral value after
normalization; they do not cause event rejection. Padding is separate from a
missing feature. C1 must verify each branch's definition and sentinel; a branch
name or comment does not establish calibrated validity. The old model's
seven-jet cap, restricted tag exposure, normalization, and charge-availability
veto impose no requirements on the fresh model. If the old model is later used
as a comparison, reproduce its own input policy in a separate evaluation path.

**R07 — No leakage.** Generator flavour, class/assignment truth, matching flags,
source IDs, split IDs, weights, and normalization factors are metadata or
supervision only. Use an explicit inference-feature allowlist. Preserve nominal
signed weights, sumw, sumw2, systematic weights, source MiniAOD identity and entry,
event identity, production/schema hashes, and group/split membership outside it.

## 4. Model and loss contract

**R08 — Shared model.** Initialize the input embedding, 64-dimensional SPANet
encoder (three shared layers, four heads), two residual context blocks (width 64,
four heads, feed-forward width 128), and assignment decoders from random weights.
Train this reconstruction backbone on the fully matched TTBB/TTtoLNu2Q mixture.
The common full-feature embedding is trainable from the start; a compatibility
adapter for the old checkpoint is unnecessary. Subsequent signal adaptation and
joint training initialize from the newly produced mixed-background checkpoint.
Save its configuration, normalization, code/data hashes, split lineage, seed,
optimizer state and weights as a new versioned artifact.

For a candidate `a = (b_h, {w1,w2}, b_l)`, define

`P(a | x) = P_h(b_h,{w1,w2} | x) P_l(b_l | x) / Z(x)`

over valid, collision-free assignments only. Count the unordered W pair once.
There are 5,940 candidates for 12 real jets. Normalize in log space with
float32 accumulation; padded jets and collisions have zero probability. The
hard prediction is the highest-probability candidate with a deterministic tie
rule. Never combine independently selected branches that reuse a jet.

**R09 — Reconstruction assists classification.** Compute candidate masses,
angles, W flavour/charge combinations, and b-role tag scores before averaging.
Pass probability-weighted means and variances through a candidate-summary MLP
(output width 32). Derive each jet's unused probability from the role marginals
and use it to pool extra-jet features. An unused jet is not automatically an
additional b jet. Combine these summaries, global embeddings, assignment
entropy/max probability and predicted quality in the classification head
(256 -> 128 -> two logits). Gradients from classification flow through the
soft assignment distribution. Detach the quality prediction on its path into
the classifier; its own quality loss still trains the quality head and encoder.
The quality head has widths 64 -> 32 -> 1. Default dropout is 0.1.

Let `s` be the W -> cb sigmoid score and `b` the extra-b sigmoid conditional on
non-b W decay. Report `pS=s`, `pBb=(1-s)*b`, and `pB0=(1-s)*(1-b)`. These sum to
one but are scores under the training distribution, not calibrated physical
event probabilities. Output the three scores, hard indices, role marginals,
assignment entropy/max probability, quality, schema version, and model hash.
Production inference requires no generator branches.

**R10 — Loss and weights.** Initial joint-training loss is

`L = L_W + L_HF + 0.3 L_assignment + 0.1 L_quality`.

Use binary cross entropy for the two classification logits and quality;
assignment uses `-log P(a_truth)` with W symmetry. Each task reduces over its own
valid weighted events. Empty tasks return a differentiable zero. Aggregate
numerators and denominators over the effective batch, including accumulation
and any distributed workers; a mean of differently sized microbatch means is
not the specified objective. No mass-chi-square penalty is enabled initially.

Use nonnegative learning weights based on abs(nominal signed event weight),
normalized within training strata; define their exact constituents in the C2
manifest. Keep the original signed weights for physical yields and uncertainties.
Changing sampling and using absolute weights changes the learned distribution;
C7 must validate signed-weight physics predictions. Never apply negative weights
directly as coefficients of an ordinary cross-entropy minimization.

## 5. Data separation, baselines, and training defaults

**R11 — Splits.** C2 freezes one common train/validation/test assignment for all
three sources before any new pretraining. Only the training groups may contribute
gradients in any stage; validation selects checkpoints and operating thresholds;
test remains reserved through all pretraining, adaptation and model selection.
An event's membership in the unused old model's training set does not itself
exclude that event from the fresh model's evaluation. Inheriting the old model's
weights would require a separate audit against that model's training history.

The October study records previous examination of the old CB and 2Q test samples.
Keep that exposure history: a new split name does not make those observations
untouched. C2 must document the final-validation strategy and which groups have
been inspected; C7 must accurately describe the independence it can establish.

Assign lineage groups 80/10/10 deterministically. Group by original MiniAOD
lineage, unioning repeated processings, historical aggregate batches where event
lineage cannot be separated, and correlated systematic replicas. Quarantine
unresolved lineage conflicts. Check identities within source lineage;
`(run,lumi,event)` alone is not a globally unique MC key across independent
datasets. C2 must retain all excluded/unknown counts.

**R12 — Source mixing.** Fresh reconstruction pretraining uses fully matched
TTBB and TTtoLNu2Q from the new training split. Start with a proposed 50:50
source-balanced exposure, cycling over each source; source names control sampling,
not truth class labels. This ratio is an initial learning choice, to be checked
in the pilot. TTBB has the same top-decay assignment task and extra jets that
must not displace correct decay jets. Unknown additional-HF class labels do not
prevent valid reconstruction supervision.

Then adapt reconstruction using fully matched signal plus both background sources.
During joint training, stratify by truth class, logging source composition. Proposed
effective batch: 128 S + 128 B_b + 128 B_0 + 128 non-b-W/unknown-HF events. Cycle
through the full background pool. If an unknown stratum is empty, redistribute
that allocation evenly over the three known classes and record the change.
Sampling proportions are learning choices, not expected event rates.

Inclusive and dedicated samples can overlap in physical phase space even when
events are distinct. Keep predictions per source until C7 has an explicit
normalization/stitching prescription. Generator/tune variations are held out
for robustness checks, not counted as new independent nominal signal events.

**R13 — Comparisons.** Required controls are reconstruction-only on the common
inputs, classifier-only, and a classifier using frozen reconstruction. For each
paired seed, initialize the joint and classifier controls from the same newly
pretrained, signal-adapted backbone. The classifier-only control omits the
assignment-summary inputs and assignment loss during classification training;
it receives the same pretraining benefit. Keep inputs, events, splits, and
optimization budgets comparable, and report the cost of shared pretraining.
Continue a reconstruction-only control with comparable update exposure for the
non-inferiority test. Include a joint model with reconstruction-summary inputs
removed as an ablation. The old Oscar-trained model is an optional historical
comparison, contingent on its own provenance and evaluation-overlap checks;
its absence never blocks the new model or its required controls.

C3 provides baseline implementations and reproducibility smoke checks; C5 runs
the small end-to-end pilot and C6 performs full pretraining and comparisons.
Record parameter counts and training/inference costs. Feature gains must not be
attributed to joint learning.

**R14 — Training defaults, subject to pilot evidence.**

| Stage | Training data and initialization | Initial schedule |
| --- | --- | --- |
| 0: fresh reconstruction pretraining | Random initialization; fully matched TTBB + TTtoLNu2Q, initially 50:50 source exposure | Reconstruction loss only; AdamW learning rate 3e-4; provisional cap 100,000 updates |
| 1: signal adaptation | New stage-0 checkpoint; fully matched TTtoLNuCB plus both backgrounds, approximately equal source exposure | One signal-training-set exposure; update backbone and assignment decoders at 3e-5 |
| 2: head warmup | Stage-1 backbone frozen; independently masked classification/quality supervision, including unmatched events | Train classification/quality heads and their summary modules for 2,000 updates at 3e-4 |
| 3: joint fine-tuning | Warmed model; all eligible supervision with independent masks | At most 50,000 updates; 3e-5 for the pretrained backbone and decoders, 3e-4 for classification/quality modules |

Use weight decay 2e-4, gradient clip 1, effective batch 512, initial microbatch
64, and mixed precision with float32 assignment normalization/losses. Validate
every 1,000 updates, with patience eight checks and three recorded seeds. For
stage 0, select by the equally source-weighted full-assignment validation
accuracy and also report each source separately. Reproduce stage 0 for each
paired seed. Later stages and comparisons share that seed's saved backbone.
The loss in R10 applies to stage 3; stage 0/1 use assignment loss alone, and
stage 2 uses classification plus quality losses.

C5 measures memory and time and reviews the proposed pretraining ratio and update
cap before the C6 production budget is fixed. Reduce microbatch and increase
accumulation if needed. No GPU-hour estimate is claimed before that measurement.

## 6. Acceptance criteria

These are engineering targets, not promised results. Version them before C6.

| Gate | Required evidence |
| --- | --- |
| Correctness | Valid probability sums, no collisions, W symmetry, jet-permutation equivariance, padding invariance, finite gradients, independent masks, empty-task behavior, consistent accumulated loss, checkpoint resume, truth-free inference |
| New checkpoint integrity | Each new stage artifact binds weights, normalization, options, source/split hashes, seed and optimizer state; save/load prediction parity and resume checks pass. Old-checkpoint parity is required only if that optional comparison is undertaken. |
| Classification benefit | At 50% signal efficiency, at least 10% relative improvement in B_b rejection over classifier-only; also report B_0 rejection and source dependence |
| Reconstruction | No more than 0.02 absolute reduction in full-assignment accuracy in any of S, B_b, B_0 versus the common-input reconstruction-only control |
| Reproducibility | Three paired seeds, identical evaluation events and weights, recorded budgets and all failed/completed runs |
| Physics validity | Signed-yield closure, statistical uncertainty, source/selection checks, detector and generator variations, defined overlap treatment, and an honest test-exposure record |

Define `R_b = 1 / epsilon_b` and improvement `R_b(joint)/R_b(classifier)-1`.
Use absolute nominal weights for the primary ML efficiency benchmark, per source;
report unweighted and signed-weight results separately. Define the primary B_b
benchmark as the dedicated TTBB source, with inclusive B_b as a required cross-check;
do not combine them without a defined mixture. Pick operating thresholds on
validation only. Final testing uses those fixed thresholds and reports the achieved
signal efficiency; never retune on test to force exactly 50%.

Require a median improvement of at least 10% over the three paired seeds, no
negative point improvement in any seed, and a positive lower 95% confidence bound
on the median improvement from paired resampling of source groups. For each class,
the reconstruction difference's lower 95% bound must be at least -0.02. Use the
same resampled groups for paired models, at least 2,000 replicates, and disclose
effective statistics and seed spread. A missing class, nonpositive signed yield,
or insufficient precision makes the relevant result inconclusive, never a pass.
C6 uses validation for selection; C7 assesses a fixed chosen candidate without
further tuning. If joint learning fails its gate, keep the strongest validated
baseline and record the failed hypothesis.

## 7. Engineering boundaries and checkpoint flow

Use the isolated `codex/grand-network-c0` branch from the recorded repository
revision. Preserve existing user changes and existing production outputs. Keep
feature extraction, truth labeling, split assignment, model, loss, evaluation,
and inference in separate modules with explicit versioned interfaces. Changes
to CMSSW conversion belong in that project's own review. Reuse the existing
uncommitted supervision prototype only after a separate review and integration;
it is not silently part of this baseline.

Pin SPANet to `46c68051fbc6178b932b8eec562c792886769511`, record local patches,
and carry each newly trained checkpoint's configs and normalization. Record resolved package
versions and accelerator details for every run. The observed BRUX environment
is an inventory, not a validated GPU lock: it currently has Rich 15 despite the
repository's `rich<14` compatibility requirement. The new environment will pin
[Rich 13.9.4](https://pypi.org/project/rich/13.9.4/) and must pass dependency and
model save/load smoke checks at C3; C5 validates training resume. Do not modify
the existing environment in place. Validate the accelerator environment inside
the C5 training pilot on Oscar; C3 development checks run on BRUX.

```mermaid
flowchart LR
  P[Completed TTBB NanoAOD + truth] --> C0[C0: contract and provenance]
  C0 --> C1[C1: input and truth audit]
  C1 --> C2[C2: common inputs and protected splits]
  C2 --> C3[C3: baseline implementations and checks]
  C3 --> C4[C4: model integration]
  C4 --> C5[C5: small training pilot]
  C5 --> C6[C6: fresh pretraining and comparisons]
  C6 --> C7[C7: independent physics validation]
  C7 --> C8[C8: inference release]
```

| Checkpoint | Deliverable and exit condition |
| --- | --- |
| C0 | Versioned specification, source/environment inventory, fresh mixed-background pretraining plan, fixed comparison definitions and explicit later-stage open items. No historical checkpoint is required. |
| C1 | Per-source feature and truth audit; approved matching/HF implementation; common selection proposal; counts of usable, unknown and fully matched events. Conversion event totals alone do not pass this gate. |
| C2 | Common datasets, branch mapping/schema, normalization, weight definitions, immutable lineage/split manifest; no train/evaluation leakage. |
| C3 | Baseline implementations, reproducibility and model save/load smoke checks, validated resolved environment, initial resource measurements. |
| C4 | Integrated model and meaningful contract/gradient/resume tests. |
| C5 | Small mixed-background pretraining through joint-training pilot, tiny-set overfit check, stable losses, resume/inference round trip, measured resource cost. |
| C6 | Full mixed-background pretraining, signal adaptation and joint training; fixed-budget comparisons, three seeds, validation-selected model, ablations and complete run ledger. |
| C7 | Frozen-candidate statistical and systematic evaluation, explicit final-test limitations, normalization/overlap prescription. |
| C8 | Versioned feature schema, preprocessing, normalization, weights, environment, checkpoint, truth-free inference and validation report. |

A failed prerequisite blocks dependent work. A checkpoint record identifies its
code/data versions, checks, results, open items, and the next allowed action.
Reading metadata during C0 is not completion of C1 or a measurement of the new
fully matched training population.
