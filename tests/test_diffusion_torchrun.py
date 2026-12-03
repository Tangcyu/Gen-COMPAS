from copy import deepcopy
from pathlib import Path
import subprocess

import pytest
import torch
import yaml

from common.runner import run_step
from tools import diffusion_torchrun as launcher
from utils import data_loader


@pytest.fixture
def prepared_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    calls = []
    def prepare(**kwargs):
        calls.append(kwargs)
        return Path(kwargs["cache_dir"])
    monkeypatch.setattr(data_loader, "prepare_coordinate_cache", prepare)
    config = {"Generative": {
        "variant": "original",   # legacy trainer launch path
        "data": {"topology_path": "topology.pdb", "dcd_path": "frames.dcd", "alignment_atomselect": "name CA"},
        "coordinate_contract": {"enabled": False},
        "device": "cuda:2", "save_dir": str(tmp_path / "models"),
        "training": {"epochs": 20, "batch_size": 32, "lr": 0.0001, "num_workers": 2,
                     "distributed": {"enabled": True, "nproc_per_node": 8, "cache_dir": str(tmp_path / "cache")}},
    }}
    return config, calls


def test_launcher_prepares_once_and_preserves_batch_and_learning_rate(prepared_inputs, monkeypatch):
    config, preparations = prepared_inputs
    original = deepcopy(config)
    launches = []
    monkeypatch.setattr(launcher.subprocess, "run", lambda command, **kwargs: launches.append((command, kwargs)))
    launcher.run_distributed_training(config)
    assert config == original
    assert len(preparations) == len(launches) == 1
    command, options = launches[0]
    assert "--nproc-per-node=8" in command and "--max-restarts=0" in command
    assert command[command.index("--module") + 1] == "common.diffusion_train"
    assert options["check"] is True
    prepared = yaml.safe_load(Path(command[-1]).read_text())["Generative"]
    assert prepared["training"]["batch_size"] == 32
    assert prepared["training"]["lr"] == 0.0001
    assert prepared["training"]["epochs"] == 20
    assert prepared["training"]["num_workers"] == 0
    assert prepared["data"]["coordinate_cache_dir"] == preparations[0]["cache_dir"]


def test_launcher_rejects_insufficient_visible_gpus_before_loading(prepared_inputs):
    config, preparations = prepared_inputs
    with pytest.raises(ValueError, match="only 8 CUDA"):
        launcher.prepare_training_config(config, nproc_per_node=9)
    assert preparations == []


def test_launcher_propagates_worker_failure(prepared_inputs, monkeypatch):
    config, _ = prepared_inputs
    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(launcher.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        launcher.run_distributed_training(config)


def test_existing_runner_dispatches_distributed_training(prepared_inputs, monkeypatch):
    config, _ = prepared_inputs
    marker = object()
    monkeypatch.setattr(launcher, "run_distributed_training", lambda received: marker if received is config else None)
    assert run_step("train_diffusion", config) is marker
