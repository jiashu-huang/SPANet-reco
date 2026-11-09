import copy
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("spanet")
from spanet_reco.training.data import (  # noqa: E402
    BLOCK_ROWS,
    PhysicalReader,
    build_index,
    load_index,
)
from spanet_reco.training.sampling import StageSampler  # noqa: E402


def test_physical_read_preserves_order_duplicates_signed_weights_and_uint64(
    c4_data, c4_specification
):
    dataset, directory, index = c4_data
    reader = PhysicalReader(dataset, index, c4_specification, cache_blocks=1)
    refs = np.array([2, 0, (1 << 32) | 4, 2, 7], dtype=np.uint64)
    b = reader.read(refs)
    assert set(b.inputs) == {"Jets", "Event"}
    assert b.inputs["Jets"].data.shape == (5, 10, 36)
    assert b.metadata["entry"].tolist() == [2**54 + 2, 2**54, 2**54 + 4, 2**54 + 2, 2**54 + 7]
    assert b.metadata["signed_weight"][-1] < 0
    assert all((v >= 0).all() for v in b.weights.values())
    assert b.targets["EVENT/extra_b_bin"].tolist() == [1, -1, 3, 1, 0]
    assert not b.masks["had_top"][1] and b.masks["EVENT/w_decay"][1]
    assert not b.masks["EVENT/extra_b_bin"][1]
    assert torch.equal(b.inputs["Jets"].data[0], b.inputs["Jets"].data[3])
    assert reader.max_loaded_rows <= BLOCK_ROWS and len(reader.cache) == 1
    assert load_index(directory)["index_hash"] == index["index_hash"]


def test_protected_splits_and_missing_sources_fail(c4_data, c4_specification):
    dataset, _, index = c4_data
    reader = PhysicalReader(dataset, index, c4_specification)
    with pytest.raises(ValueError, match="protected split"):
        reader.read(np.array([3 << 32], dtype=np.uint64))
    with pytest.raises(ValueError, match="reserved"):
        reader.read(np.array([6 << 32], dtype=np.uint64), split="test")
    reader.read(np.array([0], dtype=np.uint64))
    (dataset / index["definition"]["catalog"]["shards"][0]["relative_path"]).unlink()
    with pytest.raises(FileNotFoundError):
        reader.read(np.array([0], dtype=np.uint64))


def test_corrupt_physical_file_and_index_fail(c4_data, c4_specification):
    dataset, directory, index = c4_data
    path = dataset / index["definition"]["catalog"]["shards"][0]["relative_path"]
    with path.open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="size"):
        PhysicalReader(dataset, index, c4_specification).read(np.array([0], dtype=np.uint64))
    with (directory / "TT2Q-train-0000/matched.bin").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="row file"):
        load_index(directory)


@pytest.mark.parametrize("stage", [0, 1, 2, 3])
def test_sampling_quotas_cycles_and_restart(c4_data, c4_specification, stage):
    dataset, directory, index = c4_data
    sampler = StageSampler(directory, index, stage, 101, effective_batch=12)
    reader = PhysicalReader(dataset, index, c4_specification)
    refs = sampler.next_batch()
    batch = reader.read(refs)
    if stage == 0:
        assert np.bincount(batch.metadata["source_id"], minlength=3).tolist() == [6, 0, 6]
        assert batch.masks["had_top"].all()
    elif stage == 1:
        assert np.bincount(batch.metadata["source_id"], minlength=3).tolist() == [4, 4, 4]
        assert batch.masks["had_top"].all()
    else:
        # Synthetic background has 9 unknown rows out of 54. The first
        # 12-event batch reserves four signal slots and one unknown slot.
        assert np.bincount(batch.metadata["stratum"], minlength=4).tolist() == [4, 3, 4, 1]
    state = copy.deepcopy(sampler.state_dict())
    expected = np.concatenate([sampler.next_batch() for _ in range(20)])
    restored = StageSampler(directory, index, stage, 101, effective_batch=12)
    restored.load_state_dict(state)
    np.testing.assert_array_equal(
        expected, np.concatenate([restored.next_batch() for _ in range(20)])
    )
    for pool in sampler.pools.values():
        pool.cycle = pool.block = pool.row = pool.draws = 0
        pool._cache_key = None
        first = pool.take(pool.definition["count"])
        assert len(np.unique(first)) == len(first)
        assert pool.cycle == 1


def test_index_resume_and_empty_unknown_quota_redistribution(c4_data):
    dataset, directory, index = c4_data
    repeated = build_index(
        dataset, directory, catalog=index["definition"]["catalog"], progress=lambda _: None
    )
    assert repeated == index
    altered = copy.deepcopy(index)
    altered["pools"].pop("train/stratum3")
    sampler = StageSampler(directory, altered, 3, 101, effective_batch=512)
    sizes = []
    for _ in range(3):
        before = [p.draws for p in sampler.pools.values()]
        sampler.next_batch()
        sizes.append([p.draws - b for p, b in zip(sampler.pools.values(), before, strict=True)])
    assert np.sum(sizes, axis=0).tolist() == [512] * 3


def test_changed_sampler_configuration_rejected(c4_data):
    _, directory, index = c4_data
    state = StageSampler(directory, index, 0, 101, effective_batch=12).state_dict()
    with pytest.raises(ValueError, match="seed"):
        StageSampler(directory, index, 0, 202, effective_batch=12).load_state_dict(state)


def test_relocation_rechecks_physical_hash_and_rare_cache_is_bounded(
    c4_data, c4_specification, tmp_path
):
    dataset, _, index = c4_data
    relocated = tmp_path / "relocated"
    shutil.copytree(dataset, relocated)
    reader = PhysicalReader(relocated, index, c4_specification, cache_blocks=1, rare_cache_rows=4)
    refs = np.array([0, 6, 12, 18], dtype=np.uint64)
    expected = reader.read(refs)
    reader.cache.clear()
    before = reader.physical_blocks_read
    cached = reader.read(refs)
    assert reader.physical_blocks_read == before
    assert reader.cache_statistics()["rare_cache_hits"] == 4
    assert len(reader.rare_cache) <= 4
    assert torch.equal(expected.inputs["Jets"].data, cached.inputs["Jets"].data)
    assert expected.metadata["entry"].tolist() == cached.metadata["entry"].tolist()
    (relocated / "shards/TT2Q-train-0000.h5").unlink()
    with pytest.raises(FileNotFoundError):
        reader.read(refs)
