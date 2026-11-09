"""Deterministic block-shuffled cycles, source/label quotas, and exact cursors."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import numpy as np

SAMPLING_POLICY = "grand-network-sampling-v2"


def derived_seed(*parts):
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:8], "little")


class PoolCycle:
    """Shuffle blocks then their rows; visit each pool row once per cycle.

    This preserves bounded memory and contiguous HDF5 reads. It is deliberately
    a block shuffle, not a claim of a uniform permutation over millions of rows.
    """

    def __init__(self, directory, definition, seed, name):
        self.directory, self.definition = Path(directory), definition
        self.seed, self.name = seed, name
        if definition["count"] <= 0 or not definition["blocks"]:
            raise ValueError(f"Empty sampling pool: {name}")
        self.cycle = self.block = self.row = self.draws = 0
        self._cache_key, self._order, self._rows = None, None, None

    def state_dict(self):
        return {k: getattr(self, k) for k in ("cycle", "block", "row", "draws")}

    def load_state_dict(self, state):
        if set(state) != {"cycle", "block", "row", "draws"} or any(
            type(v) is not int or v < 0 for v in state.values()
        ):
            raise ValueError("Invalid pool cursor")
        for name, value in state.items():
            setattr(self, name, value)
        self._cache_key = None
        self._get_rows()
        if self.row > len(self._rows):
            raise ValueError("Pool cursor beyond current block")

    def _get_rows(self):
        key = (self.cycle, self.block)
        if key == self._cache_key:
            return self._rows
        blocks = self.definition["blocks"]
        if self.block >= len(blocks):
            raise ValueError("Pool cursor outside block list")
        order = np.random.default_rng(derived_seed(self.seed, self.name, self.cycle)).permutation(
            len(blocks)
        )
        bid = int(order[self.block])
        sid, relative, offset, count = blocks[bid]
        with (self.directory / relative).open("rb") as file:
            file.seek(offset * 4)
            rows = np.fromfile(file, dtype="<u4", count=count).astype(np.uint64)
        if len(rows) != count:
            raise ValueError("Truncated sampling index")
        np.random.default_rng(derived_seed(self.seed, self.name, self.cycle, bid)).shuffle(rows)
        self._rows = (np.uint64(sid) << np.uint64(32)) | rows
        self._cache_key = key
        return self._rows

    def take(self, n):
        if n < 0:
            raise ValueError("Negative sample size")
        chunks = []
        while n:
            rows = self._get_rows()
            count = min(n, len(rows) - self.row)
            chunks.append(rows[self.row : self.row + count])
            self.row += count
            self.draws += count
            n -= count
            if self.row == len(rows):
                self.row = 0
                self.block += 1
                if self.block == len(self.definition["blocks"]):
                    self.block = 0
                    self.cycle += 1
        return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint64)


class StageSampler:
    def __init__(self, directory, index, stage, seed, *, effective_batch=512):
        if stage not in (0, 1, 2, 3) or not 4 <= effective_batch <= 4096:
            raise ValueError("Invalid stage or effective batch")
        self.index_hash, self.stage, self.seed = index["index_hash"], stage, seed
        self.effective_batch, self.step = effective_batch, 0
        pools = index["pools"]
        if stage == 0:
            names = ["train/matched/TT2Q", "train/matched/TTBB"]
        elif stage == 1:
            names = ["train/matched/TTCB", "train/matched/TT2Q", "train/matched/TTBB"]
        else:
            if pools.get("train/stratum4", {}).get("count", 0):
                raise ValueError("Unknown-W sampling needs a versioned policy; frozen C2 has none")
            names = [f"train/stratum{i}" for i in range(4)]
            if not pools.get(names[-1], {}).get("count", 0):
                names.pop()
        self.names = names
        if any(pools.get(name, {}).get("count", 0) <= 0 for name in names):
            raise ValueError("A required stage sampling pool is empty")
        self.pools = {name: PoolCycle(directory, pools[name], seed, name) for name in names}
        self.pool_counts = {name: pools[name]["count"] for name in names}

    def state_dict(self):
        return {
            "policy": SAMPLING_POLICY,
            "pool_counts": self.pool_counts.copy(),
            "index_hash": self.index_hash,
            "stage": self.stage,
            "seed": self.seed,
            "effective_batch": self.effective_batch,
            "step": self.step,
            "pools": {k: v.state_dict() for k, v in self.pools.items()},
        }

    def load_state_dict(self, state):
        own = self.state_dict()
        if set(state) != set(own):
            raise ValueError("Sampler restart changed sampling policy or state schema")
        for key in ("policy", "pool_counts", "index_hash", "stage", "seed", "effective_batch"):
            if state[key] != own[key]:
                raise ValueError(f"Sampler restart changed {key}")
        if (
            set(state["pools"]) != set(self.pools)
            or type(state["step"]) is not int
            or state["step"] < 0
        ):
            raise ValueError("Changed sampler pool set or cursor")
        expected = self.draw_counts(state["step"])
        if any(state["pools"][name]["draws"] != count for name, count in expected.items()):
            raise ValueError("Sampler cursor disagrees with sampling policy")
        for name, pool in self.pools.items():
            pool.load_state_dict(state["pools"][name])
        self.step = state["step"]

    def draw_counts(self, steps):
        """Exact cumulative exposure after ``steps`` batches, without reading events.

        Stage 0/1 retain their rotating equal quotas. Stage 2/3 reserve one third
        for TTCB. Background slots include unknown counts at their unweighted
        frequency in the complete TT2Q background population; remaining slots
        balance known-zero and known-positive counts. Integer prefix differences
        carry rare fractional allocations across batches without drift or a
        minimum-per-batch quota. These are learning proportions, not yields.
        """
        if type(steps) is not int or steps < 0:
            raise ValueError("Sampling exposure requires a nonnegative integer batch count")
        if self.stage < 2:
            n = len(self.names)
            base, remainder = divmod(self.effective_batch, n)
            cycles, tail = divmod(steps, n)
            quota = [steps * base + cycles * remainder] * n
            for step in range(tail):
                for i in range(remainder):
                    quota[(step + i) % n] += 1
        else:
            total = steps * self.effective_batch
            signal = total // 3
            background = total - signal
            unknown_count = self.pool_counts.get("train/stratum3", 0)
            background_count = sum(self.pool_counts[name] for name in self.names[1:])
            unknown = background * unknown_count // background_count
            known = background - unknown
            quota = [signal, known // 2, known - known // 2]
            if "train/stratum3" in self.pools:
                quota.append(unknown)
        return dict(zip(self.names, quota, strict=True))

    def next_batch(self):
        before, after = self.draw_counts(self.step), self.draw_counts(self.step + 1)
        parts = [self.pools[name].take(after[name] - before[name]) for name in self.names]
        result = np.concatenate(parts)
        np.random.default_rng(derived_seed(self.seed, self.stage, self.step, "batch")).shuffle(
            result
        )
        self.step += 1
        return result

    def fork(self):
        return copy.deepcopy(self)

    def adaptation_complete(self):
        if self.stage != 1:
            raise ValueError("Signal exposure is a stage-1 stopping rule")
        signal = self.pools["train/matched/TTCB"]
        return signal.draws >= signal.definition["count"]
