from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import os
import pickle
import shutil
import threading
import time
import warnings

import numpy as np
import pytest

md = pytest.importorskip("mdtraj")
torch = pytest.importorskip("torch")

from utils import data_loader
from utils.coordinate_contract import create_coordinate_contract, topology_signature
from utils.data_loader import MMapProteinDataset, ProteinDataset, prepare_coordinate_cache


@pytest.fixture
def trajectory_files(tmp_path):
    topology = md.Topology()
    residue = topology.add_residue("MOL", topology.add_chain())
    atoms = [topology.add_atom(f"C{i}", md.element.carbon, residue) for i in range(4)]
    for left, right in zip(atoms, atoms[1:]):
        topology.add_bond(left, right)
    reference = np.array([[0., 0., 0.], [.2, 0., 0.], [0., .3, 0.], [0., 0., .4]], dtype=np.float32)
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], dtype=np.float32)
    moved = reference @ rotation + np.array([1., 2., 3.], dtype=np.float32)
    trajectory = md.Trajectory(np.stack([reference, moved, reference * 1.2]), topology)
    top = tmp_path / "training.pdb"
    dcd = tmp_path / "training.dcd"
    trajectory[0].save_pdb(top)
    trajectory.save_dcd(dcd)
    return top, dcd, tmp_path / "cache"


@pytest.mark.parametrize("warm_start", [False, True])
def test_cache_preserves_existing_alignment_normalization_and_metadata(trajectory_files, warm_start):
    top, dcd, cache = trajectory_files
    initial = ProteinDataset(top, dcd)
    contract = None
    if warm_start:
        contract = create_coordinate_contract(
            topology=initial.topology,
            reference_xyz=initial.reference_xyz,
            alignment_atom_indices=initial.alignment_atom_indices,
            coord_mean=torch.tensor([.1, -.2, .3]),
            coord_std=torch.tensor([.7, 1.1, 1.4]),
        )
    expected = ProteinDataset(top, dcd, coordinate_contract=contract)

    assert prepare_coordinate_cache(top, dcd, contract, cache_dir=cache) == cache
    actual = MMapProteinDataset(top, dcd, coordinate_contract=contract, cache_dir=cache)

    assert len(actual) == len(expected)
    assert actual.num_atoms == expected.num_atoms
    assert topology_signature(actual.topology) == topology_signature(expected.topology)
    for name in ("reference_xyz", "alignment_atom_indices", "coord_mean", "coord_std"):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name))
    frames = torch.stack([actual[i]["coords"] for i in range(len(actual))])
    torch.testing.assert_close(frames, expected.coords)
    torch.testing.assert_close(actual.unnormalize(frames), expected.unnormalize(expected.coords))
    for actual_value, expected_value in zip(actual.get_normalization_constants(), expected.get_normalization_constants()):
        torch.testing.assert_close(actual_value, expected_value)


def test_cache_reuses_mapping_and_copies_only_requested_frame(trajectory_files, monkeypatch):
    top, dcd, cache = trajectory_files
    prepare_coordinate_cache(top, dcd, cache_dir=cache)
    metadata_mtime = (cache / "metadata.pt").stat().st_mtime_ns

    def unexpected_eager_load(*args, **kwargs):
        pytest.fail("A valid cache must not reload the full trajectory")

    monkeypatch.setattr(data_loader, "ProteinDataset", unexpected_eager_load)
    prepare_coordinate_cache(top, dcd, cache_dir=cache)
    assert (cache / "metadata.pt").stat().st_mtime_ns == metadata_mtime
    actual = MMapProteinDataset(top, dcd, cache_dir=cache)
    assert isinstance(actual.coords, np.memmap)
    assert not actual.coords.flags.writeable
    with warnings.catch_warnings(record=True) as caught:
        item = actual[0]["coords"]
    assert not caught
    assert item.shape == (actual.num_atoms, 3)
    assert item.dtype == torch.float32
    assert not np.shares_memory(actual.coords, item.numpy())
    original = actual[0]["coords"]
    item.zero_()
    torch.testing.assert_close(actual[0]["coords"], original)

    # Spawned workers must reopen the mapping instead of pickling its contents.
    assert "coords" not in actual.__getstate__()
    restored = pickle.loads(pickle.dumps(actual))
    assert isinstance(restored.coords, np.memmap)
    torch.testing.assert_close(restored[0]["coords"], original)


@pytest.mark.parametrize("changed_input", ["topology", "trajectory", "trajectory_path", "contract", "alignment"])
def test_stale_cache_is_rejected_and_preparation_rebuilds(trajectory_files, changed_input):
    top, dcd, cache = trajectory_files
    initial = ProteinDataset(top, dcd)
    contract = create_coordinate_contract(
        topology=initial.topology, reference_xyz=initial.reference_xyz,
        alignment_atom_indices=initial.alignment_atom_indices,
        coord_mean=initial.coord_mean, coord_std=initial.coord_std,
    )
    prepare_coordinate_cache(top, dcd, contract, cache_dir=cache)
    before = torch.load(cache / "metadata.pt", weights_only=True)["fingerprint"]
    selection = "all"
    if changed_input == "topology":
        stat = top.stat()
        os.utime(top, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    elif changed_input == "trajectory":
        frames = md.load_dcd(str(dcd), top=str(top))
        frames.join(frames[0]).save_dcd(dcd)
    elif changed_input == "trajectory_path":
        copied = dcd.with_name("copied.dcd")
        shutil.copy2(dcd, copied)
        dcd = copied
    elif changed_input == "contract":
        contract = deepcopy(contract)
        contract["coord_mean"] += .1
    else:
        selection = "index < 3"

    with pytest.raises(ValueError, match="stale"):
        MMapProteinDataset(top, dcd, selection, coordinate_contract=contract, cache_dir=cache)
    prepare_coordinate_cache(top, dcd, contract, selection, cache_dir=cache)
    actual = MMapProteinDataset(top, dcd, selection, coordinate_contract=contract, cache_dir=cache)
    expected = ProteinDataset(top, dcd, selection, coordinate_contract=contract)
    assert len(actual) == len(expected)
    torch.testing.assert_close(actual[0]["coords"], expected[0]["coords"])
    assert torch.load(cache / "metadata.pt", weights_only=True)["fingerprint"] != before
    # Only the generation named by metadata.pt remains on disk.
    current = torch.load(cache / "metadata.pt", weights_only=True)["coords_file"]
    assert [path.name for path in cache.glob("coords-*.npy")] == [current]


def test_concurrent_preparation_loads_eager_dataset_once(trajectory_files, monkeypatch):
    top, dcd, cache = trajectory_files
    start = threading.Barrier(2)
    calls = []

    def counted_dataset(*args, **kwargs):
        calls.append(1)
        time.sleep(.05)
        return ProteinDataset(*args, **kwargs)

    def prepare():
        start.wait(timeout=10)
        return prepare_coordinate_cache(top, dcd, cache_dir=cache)

    monkeypatch.setattr(data_loader, "ProteinDataset", counted_dataset)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: prepare(), range(2)))
    assert results == [cache, cache]
    assert len(calls) == 1
    assert len(MMapProteinDataset(top, dcd, cache_dir=cache)) == 3


def test_failed_publication_preserves_previous_metadata(trajectory_files, monkeypatch):
    top, dcd, cache = trajectory_files
    prepare_coordinate_cache(top, dcd, cache_dir=cache)
    previous_metadata = (cache / "metadata.pt").read_bytes()
    previous = MMapProteinDataset(top, dcd, cache_dir=cache)
    original_frame = previous[0]["coords"]

    def failed_save(*args, **kwargs):
        raise OSError("simulated metadata write failure")

    monkeypatch.setattr(torch, "save", failed_save)
    with pytest.raises(OSError, match="simulated"):
        prepare_coordinate_cache(top, dcd, alignment_atomselect="index < 3", cache_dir=cache)
    assert (cache / "metadata.pt").read_bytes() == previous_metadata
    assert not list(cache.glob(".coords-*"))
    assert not list(cache.glob(".metadata-*"))
    restored = MMapProteinDataset(top, dcd, cache_dir=cache)
    torch.testing.assert_close(restored[0]["coords"], original_frame)


def test_inputs_changed_during_preparation_are_not_published(trajectory_files, monkeypatch):
    top, dcd, cache = trajectory_files

    def changing_dataset(*args, **kwargs):
        dataset = ProteinDataset(*args, **kwargs)
        stat = dcd.stat()
        os.utime(dcd, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
        return dataset

    monkeypatch.setattr(data_loader, "ProteinDataset", changing_dataset)
    with pytest.raises(RuntimeError, match="inputs changed"):
        prepare_coordinate_cache(top, dcd, cache_dir=cache)
    assert not (cache / "metadata.pt").exists()
    assert not list(cache.glob(".coords-*"))
