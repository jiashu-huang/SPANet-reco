# Grand network: physics clarifications, 2026-10-29

Decision record: `physics-clarifications-20261029-v1`.
Source: the user's answers to the six meeting-preparation questions.
Applies to the [C0 contract](c0-specification.md) and
[native B0 baseline](b0-native-joint.md), `grand-network-v7`.
This addendum records physics interpretation and deferred decisions. It does
not revise the frozen processor schema or numerical training defaults.
The sample scope remains 2024.

## Confirmed decisions

1. **TTCB with additional b radiation remains signal.** The reconstruction
   objective is to recover the top-decay b jets and the W-daughter pair in the
   presence of additional b jets. The two truth attributes remain `w_decay`
   and `n_extra_b_quarks`. Additional b activity does not change a TTCB event
   into TT2Q or remove it from the signal benchmark. This confirms the existing
   C0 definition of `S` as TTCB at any extra-b multiplicity.
2. **Background rejection and reconstruction accuracy remain the B0 measures
   of success.** The answer accepts these measures; it does not establish new
   numerical performance guarantees or a downstream fit objective. Existing
   numerical targets retain their engineering-target status.
3. **The reconstructed W is an unordered jet pair.** Either daughter may be a
   b jet. The targets `{c,b}` and `{b,c}` describe the same correct pair,
   including the charge-conjugate decay. Slot names `q1` and `q2` impose no
   light-flavor requirement. All real retained jets remain eligible for either
   W slot, including jets with large b-tag scores.
4. **Apply the b-tag selection to the reconstructed pair afterwards.** The
   analysis will use b-tag scores to choose a b candidate and identify the
   other jet as the c candidate under the TTCB hypothesis. This is an inferred
   flavor assignment, not a generator-truth determination. The particular
   tagger, working point, and handling of pairs with zero or two passing jets
   are not specified by this answer. No new cut is introduced here.

Fully matched TTCB events, including those with extra b radiation, must be
available in signal adaptation and joint training. Background-only
reconstruction pretraining does not by itself teach the W-to-cb assignments.
Keep the existing sequence of mixed TT2Q/TTBB pretraining followed by signal
adaptation and joint training. B0 assigns the four decay jets; it has no separate
per-jet QCD-origin output. Its ability to avoid substituting additional b jets
for decay jets must be measured on truth-matched validation events.

## Decisions on hold

- **Question 2:** final additional-b jet definition and its use in analysis
  categories. Preserve the agreed exact extra-quark truth label. Existing
  auxiliary jet definitions and the sample partition remain provisional; this
  answer does not approve a new jet category or a change to the quark count.
- **Question 5:** control samples, jet-charge/heavy-flavor validation, and
  systematic-variation requirements. These remain later physics-validation
  work, without selecting new samples or variations in this addendum.
- **Question 3:** the user requested the source passage for review. The
  reference below documents the existing provisional sample-combination
  proposal; supplying it does not constitute final approval of combined yields
  or a decision to include the separate DPS sample.

## AN-25-214 reading guide

Checked directly against the local
[AN-25-214 v5 PDF](../../../../References/AN-25-214.pdf).
Printed page numbers are two smaller than the PDF viewer's page numbers.

| Passage | Printed pages | PDF pages | Relevant content |
| --- | --- | --- | --- |
| Section 2.2.2, Modeling of the tt+HF background | 7–9 | 9–11 | Motivation for dedicated four-flavor TTBB and the separate DPS contribution. |
| Section 2.2.3, Categorization of the tt+jets processes | 9–10 | 11–12 | Additional generator-jet categories using ghost-hadron matching and GenHFHadronMatcher; pT > 20 GeV and abs(eta) < 2.4. |
| Section 2.2.4, Merging of the tt+jets samples | 10–11 | 12–13 | Source partition, normalization prescription, Figure 4, and the DPS continuation. |
| Table 2 | 8 | 10 | 2024 sample list; semileptonic TTBB 15.84 pb, with average genWeight listed as its source; separate semileptonic DPS 2.896 pb. |

The source partition is explicit in section 2.2.4, lines 240–242: take the
additional-b categories from the four-flavor TTBB sample, and the additional-c
and light-flavor categories from inclusive ttbar. Lines 244–247 describe the
pre-fit normalization: average generator weight for the TTBB contribution and
the stated inclusive cross section for inclusive ttbar. Lines 248–255, on the
next page, explain that the partition removes the inclusive sample's DPS
contribution and that a dedicated DPS sample supplies it.

The note's Table 2 value of 15.84 pb is distinct from our exact sample's
provisional 16.01165517 pb mean-weight value. The earlier processor decision
record documents that calculation. This addendum leaves the provisional rate
and the pending source-partition validation unchanged.

## Checks required when implementing B0

- Validate that either ordering of a correct W pair receives the same
  symmetry-aware assignment loss.
- Verify that a retained b-like jet can occupy either W slot and that no
  flavor veto restricts the assignment candidates.
- Report W-pair and full-assignment accuracy for TTCB with and without extra
  b radiation, as well as TT2Q and dedicated TTBB. Evaluate confusion between
  true decay jets and additional b jets where truth is available.
- Evaluate any subsequent b/c choice separately from unordered W-pair
  reconstruction, once the tagging selection is specified.

These are requirements for the later model implementation and validation;
this decision record is not evidence of a trained or tested model.
