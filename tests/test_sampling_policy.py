"""Sampling regressions on synthetic indices; no MC optimizer training."""

import copy
from fractions import Fraction

import numpy as np
import pytest

from spanet_reco.training.sampling import SAMPLING_POLICY, StageSampler


def make_index(directory, counts=(19, 900, 97, 3), *, write_rows=True):
    pools = {}
    for sid, count in enumerate(counts):
        if not count:
            continue
        name = f"stratum{sid}.bin"
        if write_rows:
            np.arange(count, dtype="<u4").tofile(directory / name)
        pools[f"train/stratum{sid}"] = {"count": count, "blocks": [[sid, name, 0, count]]}
    for name, sid in (("TT2Q", 1), ("TTCB", 0), ("TTBB", 2)):
        pools[f"train/matched/{name}"] = copy.deepcopy(pools[f"train/stratum{sid}"])
    return {"index_hash": "synthetic-sampling-policy", "pools": pools}


@pytest.mark.parametrize("stage", [2, 3])
def test_rare_unknown_rows_are_retained_without_a_minimum_batch_quota(tmp_path, stage):
    sampler = StageSampler(tmp_path, make_index(tmp_path), stage, 101, effective_batch=12)
    totals = np.zeros(4, dtype=int)
    unknown = []
    empty_unknown_batches = 0
    for _ in range(250):
        refs = sampler.next_batch()
        strata = (refs >> np.uint64(32)).astype(int)
        counts = np.bincount(strata, minlength=4)
        totals += counts
        assert len(refs) == 12 and counts[0] == 4 and counts[3] <= 1
        empty_unknown_batches += int(counts[3] == 0)
        unknown.extend(refs[strata == 3].tolist())
    # 2,000 background draws, of which 3/1,000 are unknown. Every unknown
    # row must be visited before reuse; the other background groups balance.
    assert totals.tolist() == [1000, 997, 997, 6]
    assert empty_unknown_batches == 244
    assert len(set(unknown[:3])) == len(set(unknown[3:])) == 3
    assert set(unknown[:3]) == set(unknown[3:])
    assert sampler.pools["train/stratum3"].cycle == 2


@pytest.mark.parametrize("stage", [2, 3])
@pytest.mark.parametrize("effective_batch", [4, 12, 512])
def test_real_population_projection_and_integer_rounding_bound(tmp_path, stage, effective_batch):
    # Frozen C2 population sizes only; no physical event rows are opened here.
    counts = (2_340_982, 54_483_098, 10_729_128, 3_250)
    sampler = StageSampler(
        tmp_path,
        make_index(tmp_path, counts, write_rows=False),
        stage,
        101,
        effective_batch=effective_batch,
    )
    rate = Fraction(counts[3], sum(counts[1:]))
    for steps in (0, 1, 58, 59, 2_000, 50_000, 10**12):
        draws = sampler.draw_counts(steps)
        assert sum(draws.values()) == steps * effective_batch
        signal, zero, positive, unknown = draws.values()
        assert 0 <= Fraction(steps * effective_batch, 3) - signal < 1
        background = zero + positive + unknown
        assert 0 <= background * rate - unknown < 1
        assert abs(zero - positive) <= 1
    if effective_batch == 512:
        assert sampler.draw_counts(58)["train/stratum3"] == 0
        assert sampler.draw_counts(59)["train/stratum3"] == 1
        assert sampler.draw_counts(2_000)["train/stratum3"] == 34
        assert sampler.draw_counts(50_000)["train/stratum3"] == 850
    assert sampler.step == 0 and all(p.draws == 0 for p in sampler.pools.values())


def test_restart_before_a_rare_draw_and_paired_controls_match_exactly(tmp_path):
    index = make_index(tmp_path)
    sampler = StageSampler(tmp_path, index, 3, 101, effective_batch=12)
    for _ in range(41):
        sampler.next_batch()
    assert sampler.pools["train/stratum3"].draws == 0
    state = sampler.state_dict()
    assert state["policy"] == SAMPLING_POLICY
    restored = StageSampler(tmp_path, index, 3, 101, effective_batch=12)
    restored.load_state_dict(state)
    arms = [sampler.fork() for _ in range(4)]
    expected = [sampler.next_batch() for _ in range(150)]
    assert int((expected[0] >> np.uint64(32) == 3).sum()) == 1
    for other in (restored, *arms):
        for refs in expected:
            np.testing.assert_array_equal(other.next_batch(), refs)
        assert other.state_dict() == sampler.state_dict()


@pytest.mark.parametrize("damage", ["legacy", "policy", "pool_counts", "cursor"])
def test_incompatible_policy_population_and_cursor_cannot_resume(tmp_path, damage):
    index = make_index(tmp_path)
    sampler = StageSampler(tmp_path, index, 3, 101, effective_batch=12)
    sampler.next_batch()
    state = sampler.state_dict()
    if damage == "legacy":
        state.pop("policy")
        state.pop("pool_counts")
    elif damage == "policy":
        state["policy"] = "equal-four-strata"
    elif damage == "pool_counts":
        state["pool_counts"]["train/stratum3"] += 1
    else:
        state["pools"]["train/stratum3"]["draws"] += 1
    target = StageSampler(tmp_path, index, 3, 101, effective_batch=12)
    before = target.state_dict()
    with pytest.raises(ValueError, match="policy|pool_counts"):
        target.load_state_dict(state)
    assert target.state_dict() == before


@pytest.mark.parametrize("stage", [0, 1])
@pytest.mark.parametrize("batch", [5, 512])
def test_reconstruction_stage_order_is_unchanged(tmp_path, stage, batch):
    from spanet_reco.training.sampling import derived_seed

    sampler = StageSampler(tmp_path, make_index(tmp_path), stage, 101, effective_batch=batch)
    old_pools = copy.deepcopy(sampler.pools)
    n = len(old_pools)
    for step in range(20):
        quota = np.full(n, batch // n, dtype=int)
        for i in range(batch % n):
            quota[(step + i) % n] += 1
        expected = np.concatenate(
            [pool.take(int(count)) for pool, count in zip(old_pools.values(), quota, strict=True)]
        )
        np.random.default_rng(derived_seed(101, stage, step, "batch")).shuffle(expected)
        np.testing.assert_array_equal(sampler.next_batch(), expected)


def test_empty_unknown_pool_balances_all_three_supported_groups(tmp_path):
    sampler = StageSampler(
        tmp_path, make_index(tmp_path, (19, 900, 97, 0)), 3, 101, effective_batch=512
    )
    rows = np.concatenate([sampler.next_batch() for _ in range(3)])
    assert np.bincount((rows >> np.uint64(32)).astype(int)).tolist() == [512, 512, 512]
    assert "train/stratum3" not in sampler.pools
