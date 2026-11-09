# Sampling correction after C5

Policy: `grand-network-sampling-v2`, November 9, 2026.
**Implemented and validated.** See the
[validation record](sampling-validation-2026-11-09.json).
The user requested this correction after C5 found excessive reuse of the
unknown-extra-b background pool. This replaces the provisional stage-2/3 quotas
in C0 and the historical C4 configuration. C5's archived results retain the
original policy.

## What changes

The old sampler gave 128 of every 512 events to just **3,250 background events
with unknown extra-b truth**. A 50,000-batch run would draw them 6.4 million
times, averaging about 1,969 uses per event.

The corrected sampler uses:

1. One third TTCB, with all count categories retained.
2. Two thirds background, including both TT2Q and TTBB sources by their truth.
3. Within background slots, unknown counts at their observed **unweighted MC
   frequency**. Split the remaining slots equally between known-zero and
   known-positive extra-b counts.

The unknown fraction is **3,250 / 65,215,476 background events**, about 0.00498%.
It is a missing-label population, so it no longer receives the same exposure as
a physics category. Using its observed frequency retains those events without
inventing a minimum quota or a cross-section mixture. Sampling proportions are
learning choices, not physical expected yields.

For batch size 512, this means approximately one unknown-count background event
every **59 batches**, with about 170–171 events from each main group per batch.
Fractional allocations carry across batches; most batches contain no unknown
background. An empty unknown pool gives equal exposure to the other three groups.

| Batch attempts | Old unknown-background draws | Corrected draws | Corrected draws / 3,250 events |
| --- | ---: | ---: | ---: |
| 2,000 | 256,000 | 34 | 0.0105 |
| 50,000 | 6,400,000 | 850 | 0.2615 |

These are exposure projections, not approved production budgets. AMP-skipped
attempts still consume events; a fixed number of successful optimizer updates
may require additional attempts. Each pool visits all its rows before cycling.

## Exact allocation and restart

For a prefix of `D` event draws, the sampler assigns:

```text
TTCB       = floor(D / 3)
background = D - TTCB
unknown    = floor(background × N_unknown / N_background)
known      = background - unknown
known_zero = floor(known / 2)
known_plus = known - known_zero
```

Each batch takes the difference between successive prefixes. All calculations
use integers, including the background fraction. Rounding stays below one event
for the unknown allocation and does not accumulate with run length. The known
background groups differ by at most one cumulative draw. Both stages 2 and 3,
and every paired control, use this rule. Signal events with unknown counts stay
in the TTCB pool.

Stage 0's 50:50 matched TT2Q/TTBB sequence and stage 1's equal-source sequence
are preserved exactly. The C2 events, labels, weights and independent loss masks
are reused unchanged. An unknown count masks only the count loss; valid W truth
and fully matched reconstruction truth remain usable. No new b-tag veto or
restriction on W daughters is introduced.

Sampler state now records the policy version and pool sizes. Restart rejects
an old or different policy, changed populations, or draw cursors inconsistent
with the recorded batch position. Distributed workers also compare their
initial sampler definitions. New pilot plans explicitly bind this policy and
the input pool sizes; old plans cannot silently launch the revised sampler.

The existing strict training-source check also rejects old optimizer artifacts
under modified code. Reproduce or inspect the original C5 artifacts from its
preserved checkout at `fc22e49`, in
`/isilon/export/home/jhuan166/Vcb/worktrees/grand-network-c5-20261108`.

## Validation

Targeted tests cover rare-event retention, population-proportional exposure,
rounding over long runs, unchanged stage-0/1 ordering, exact restart immediately
before a rare draw, paired controls, empty pools and incompatible-policy rejection.
The native model/engine tests exercise independent masks and single-/two-process
synthetic restart with the new sampler.

The real-data audit checks 50,000 batch allocations against the frozen C4 index.
For each of seeds 101, 202 and 303, it reads the first batch and the first batch
containing an unknown-count background, then verifies their labels and masks.
It performs no optimizer updates and reads no validation or test rows.

**Results:** 67 targeted tests passed, including 18 new sampler cases and the
two-process synthetic restart test. The audit read **3,072 real training rows**
across three seeds. In each seed, batch 59 contained the first unknown-count
background. All three of those events retained valid W-decay and full-assignment
supervision, with only the count loss masked. The sampler, reader and objective
checks passed; lint and formatting checks passed as well.

```bash
PYTHONPATH=src python scripts/check_sampling_policy.py \
  C2_DATASET C4_INDEX C3_SPECIFICATION NEW_REPORT.json
```

Full training budgets and model-selection rules remain C6 work. This correction
does not by itself establish improved physics performance.
