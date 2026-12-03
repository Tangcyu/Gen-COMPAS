"""Data partitioning and checkpoint boundaries used by the torchrun trainer."""

import copy

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mdtraj")

from common import diffusion_train
from utils import data_loader


class TinyCachedDataset(torch.utils.data.Dataset):
    num_atoms = 1

    def __init__(self, **kwargs):
        self.cache_dir = kwargs["cache_dir"]

    def __len__(self):
        return 16

    def __getitem__(self, index):
        return {"coords": torch.tensor([[float(index), 0.0, 0.0]])}


def test_distributed_loader_partitions_frames_and_changes_epoch(monkeypatch):
    monkeypatch.setattr(data_loader, "MMapProteinDataset", TinyCachedDataset, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = dict(topology_path="top.pdb", dcd_path="frames.dcd", coordinate_cache_dir="cache")
    training = dict(batch_size=2, num_workers=8)
    loaders = [
        diffusion_train.setup_dataloader(config, training, rank=rank, world_size=2)[1]
        for rank in range(2)
    ]
    first = [list(loader.sampler) for loader in loaders]
    assert set(first[0]).isdisjoint(first[1])
    assert sorted(first[0] + first[1]) == list(range(16))
    assert all(loader.batch_size == 2 and loader.num_workers == 0 for loader in loaders)
    for loader in loaders:
        loader.sampler.set_epoch(1)
    second = [list(loader.sampler) for loader in loaders]
    assert first != second
    assert sorted(second[0] + second[1]) == list(range(16))


def test_distributed_loader_refuses_eager_trajectory_copies():
    with pytest.raises(ValueError, match="coordinate_cache_dir"):
        diffusion_train.setup_dataloader(
            dict(topology_path="top.pdb", dcd_path="frames.dcd"),
            dict(batch_size=2), world_size=8,
        )


def test_checkpoint_wrapper_preserves_gradients_without_input_gradients():
    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(3, 3)

        def forward(self, coordinates, timesteps):
            return self.layer(coordinates) + timesteps[:, None]

    original = Network()
    checkpointed = copy.deepcopy(original)
    coordinates = torch.randn(2, 3)
    timesteps = torch.tensor([1.0, 2.0])
    original(coordinates, timesteps).square().mean().backward()
    diffusion_train._CheckpointedModel(checkpointed)(coordinates, timesteps).square().mean().backward()
    for expected, actual in zip(original.parameters(), checkpointed.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad)


def test_saved_weights_keep_original_parameter_names_and_replace_atomically(tmp_path):
    model = torch.nn.Linear(3, 3)
    target = tmp_path / "best_model.pt"
    diffusion_train._save_model_weights(model, str(target))
    state = torch.load(target, map_location="cpu", weights_only=True)
    assert set(state) == {"weight", "bias"}
    assert not (tmp_path / "best_model.pt.tmp").exists()
    restored = torch.nn.Linear(3, 3)
    restored.load_state_dict(state, strict=True)
    for expected, actual in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(actual, expected)


def test_one_torchrun_worker_uses_visible_local_device(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    devices = []
    monkeypatch.setattr(torch.cuda, "set_device", devices.append)
    monkeypatch.setattr(
        diffusion_train, "_train_diffusion_model",
        lambda config, device, rank, world_size: (device, rank, world_size),
    )
    result = diffusion_train.train_diffusion_model(dict(device="cuda:2"))
    assert result == (torch.device("cuda:0"), 0, 1)
    assert devices == [0]
