# B0: native SPANet joint reconstruction and classification

Decision: 2026-10-28, `grand-network-v7`. B0 is the first joint-model baseline.
The user selected SPANet's native assignment and event-classification heads.
This records the design and configuration fragments; no MC training run has started.
C1, the [C2 common dataset](c2-dataset.md), and the [C3 model and control
checks](c3-model.md) are complete. The [C4 runtime integration](c4-training.md)
is also complete. C5 validates training on Oscar.
The [B0 processor profile](../../../../Calib_ChargeTagger_JH/docs/b0-input-profile.md)
is ready at release `b0-processor-20261028-v1`; three-source pilots validate
the observable features, zero-charge decoding, truth labels and matching.
The completed C2 guide records the schema-2 HDF5 mapping, protected split
manifest, train-only normalization and production validation.

## Architecture

Use SPANet commit `46c68051fbc6178b932b8eec562c792886769511`, a shared encoder
of width 64 with three layers and four attention heads, and native decoders.
The hadronic branch assigns `(b, {q1,q2})`; the leptonic branch assigns `b`.
Decode with SPANet's native collision-removing assignment selection. Its greedy
selection is not an exhaustive maximum of the product of branch probabilities.
Record the decoder version in each artifact and test the four-jet distinctness.

Two native event-classification heads read the shared event embedding, with
two hidden layers each. The W head has two softmax logits. The count head
has five softmax logits for `0,1,2,3,>=4`, as frozen in C2. Bins 1 and 3 have no
observed support in this production but remain in the vocabulary. Both losses
train the shared encoder. Classification does not backpropagate through the
assignment probabilities or assignment decoders.
There are no added context blocks, candidate-summary inputs, unused-jet pooling,
or supervised quality head in B0. Native detection outputs are not validated
quality scores when their loss is disabled and must not be published as such.

The exact extra-quark count remains truth metadata. The two output distributions
are marginals; their product is not presented as a joint probability. TTBB is
source provenance. TTCB events with extra b radiation retain their TTCB label.

## Configuration and dataset boundary

- [Output fragment](../../configs/grand-network/b0-native-joint.outputs.yaml):
  assignment topology, W-daughter symmetry and the two classification targets.
- [Model/loss options](../../configs/grand-network/b0-native-joint.options.json):
  architecture and joint-stage loss switches. Both assignment and classification
  scales start at 1.0. Detection, regression and KL losses are disabled.
- [C0 contract](c0-contract.json): selection, features, masks, weights, splits,
  training stages and acceptance gates.

C2 combines the output fragment with the common, audited `INPUTS` mapping and
publishes complete reconstruction-only and joint event files. The source
fragments contain no dataset paths or training schedule. They must not be used
with the old seven-jet, restricted-tag dataset as if it met the common-input
contract. The user chose
up to ten jets for B0. Keep selection, feature slots, source-index mapping and
matching coverage consistent; C1 records truncation under that choice.

| HDF5 target | Source and encoding |
| --- | --- |
| `CLASSIFICATIONS/EVENT/w_decay` | `GenWDecay`: int64 0 = TT2Q, 1 = TTCB; -1 when `GenWDecayValid` is false |
| `CLASSIFICATIONS/EVENT/extra_b_bin` | Valid `GenNExtraBQuarks` mapped to 0, 1, 2, 3, 4 for >=4; int64 -1 when `GenNExtraBQuarksValid` is false |
| `TARGETS/had_top/{b,q1,q2}` and `TARGETS/lep_top/b` | Indices into the retained jets; four distinct real jets with validated full matching |
| `TARGETS/had_top/MASK` and `TARGETS/lep_top/MASK` | Both equal the event's validated full-match mask |

Keep exact counts and independent truth-validity flags outside inference inputs.
Retain the existing `GenWLeptonFlavor` as additional truth metadata (11/13/15,
0 for unavailable), including selected tau-fed electron/muon events. It is not
a third classification target and must not enter the observable feature list.
An unknown count must stay -1 when forming bins; never clip it into +0B.
All known count labels train the count head, including those in TTCB events.
Keep unmatched events for the classification tasks with known truth. The
`partial_events: true` option and the dataset builder must both permit them.

SPANet infers the number of classes from the training target maximum plus one.
C2 verified that native SPANet infers two/five classes and that targets are in
range. C3 must preserve those head dimensions, including the unsupported odd
bins; do not collapse the mapping or add fake labeled events.

## Training and implementation checkpoints

1. **C1/C2:** audit truth and matching, produce common inputs, freeze lineage
   splits before pretraining, and measure usable events and count-bin support.
2. **C3/C4:** implement B0 first and verify forward/save-load behavior, masking,
   finite losses and gradients, weighted reductions, and inference without truth.
3. **C5:** run the B0 pilot on Oscar. Start with fresh, fully matched TTBB plus
   TTtoLNu2Q reconstruction pretraining, then signal adaptation, classifier
   warmup and joint fine-tuning. BRUX handles preparation and evaluation.
4. **C6/C7:** compare B0 with reconstruction-only, classifier-only and frozen
   backbone controls using common splits, inputs, paired seeds and budgets.
   Measure rejection at the validation-chosen 50% signal-efficiency point and
   reconstruction non-inferiority as specified in C0.

Stage 0/1 event files omit `CLASSIFICATIONS` and disable classification loss.
Introduce both event heads at stage 2 and transfer the encoder and assignment
weights explicitly. This avoids inferring a one-class W head from background-only
pretraining. Freeze the backbone and its normalization state during head warmup;
enable joint training in stage 3. C4 now implements these stage transitions and
the sampler; see the runtime guide for the tested behavior.

The architecture is native SPANet; satisfying our supervision contract still
requires a small training/data adapter. In the pinned upstream code, an entire
classification minibatch of -1 labels gives an empty mean loss, the reported
classification accuracy includes unknown labels, and classification loss has no
per-event weight argument. The C4 adapter guards empty tasks, masks metrics and
implements the specified per-task weighted reduction over the effective batch. Keep these
changes separate from model architecture. This revision does not claim those
runtime changes are implemented or tested.

## Later extension

The previous candidate-summary design is B1, a deferred proposal. It would feed
probability-weighted W/top features and unused-jet summaries to classification.
Implement and benchmark B0 first. Use B0's validation results to decide whether
to activate B1, freeze its comparison protocol, and measure any added benefit.
The old proposal's context-block initialization and loss coefficients do not
silently become part of B0 or of a later matched comparison.

## Upstream references

- [Semileptonic ttH guide](https://github.com/Alexanders101/SPANet/blob/46c68051fbc6178b932b8eec562c792886769511/docs/TTH.md): joint objectives and HDF5 targets.
- [Network forward pass](https://github.com/Alexanders101/SPANet/blob/46c68051fbc6178b932b8eec562c792886769511/spanet/network/jet_reconstruction/jet_reconstruction_network.py#L81-L125): shared event embedding and assignment branches.
- [Classification decoder](https://github.com/Alexanders101/SPANet/blob/46c68051fbc6178b932b8eec562c792886769511/spanet/network/layers/classification_decoder.py): one native head for each event target.
- [Training loss](https://github.com/Alexanders101/SPANet/blob/46c68051fbc6178b932b8eec562c792886769511/spanet/network/jet_reconstruction/jet_reconstruction_training.py#L176-L201): classification reduction and unknown-label handling.
