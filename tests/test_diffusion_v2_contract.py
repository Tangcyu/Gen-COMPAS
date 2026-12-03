"""Enhanced (v2) diffusion integration with the coordinate contract and AutoNoise."""

from __future__ import annotations

from pathlib import Path

import mdtraj as md
import numpy as np
import pytest
import torch

from common.config import DEFAULT_CONFIG, deep_merge
from common.diffusion_autonoise import generate_mixed_noise_v2
from common.diffusion_v2_sample import load_v2_sampling_assets
from common.diffusion_v2_train import (
    build_enhanced_model,
    contract_iso_std,
    train_diffusion_model_v2,
)
from utils.coordinate_contract import load_coordinate_contract
from utils.diffusion_v2 import EnhancedDiffusion

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def _dataset(tmp_path: Path, n_frames: int = 24):
    psf = EXAMPLES_DIR / "1.NANMA/NAMD_inputs/TOP_files/alad_heavy.psf"
    top = md.load_psf(str(psf))
    full = md.load(
        str(EXAMPLES_DIR / "1.NANMA/NAMD_inputs/TOP_files/A.pdb"),
        top=str(EXAMPLES_DIR / "1.NANMA/NAMD_inputs/TOP_files/alad.psf"),
    )
    base = full.xyz[0, full.topology.select("not element H")]
    rng = np.random.default_rng(0)
    frames = np.stack([base + rng.normal(0, 0.015, base.shape) for _ in range(n_frames)]).astype(np.float32)
    dcd = tmp_path / "train.dcd"
    md.Trajectory(frames, top).save_dcd(str(dcd))
    return psf, dcd, top


def _generative(tmp_path, psf, dcd, save_dir, **extra):
    config = deep_merge(DEFAULT_CONFIG["Generative"], {
        "variant": "enhanced", "device": "cpu", "save_dir": str(save_dir),
        "data": {"dcd_path": str(dcd), "topology_path": str(psf)},
        "model": {"node_feature_dim": 16, "time_embedding_dim": 16, "hidden_dim": 32,
                  "num_schnet_layers": 1, "num_gat_layers": 1, "residue_attn_heads": 2, "k_neighbors": 4},
        "diffusion": {"timesteps": 10, "beta_schedule": "cosine"},
        "training": {"epochs": 1, "batch_size": 8, "lr": 1e-3, "num_workers": 0, "save_interval": 1},
        "enhanced": {"use_bf16": False, "sampling_steps": 4},
    })
    return deep_merge(config, extra)


def test_enhanced_training_writes_isotropic_contract_and_warm_starts_from_it(tmp_path):
    psf, dcd, _ = _dataset(tmp_path)
    first = tmp_path / "it0"
    train_diffusion_model_v2(_generative(tmp_path, psf, dcd, first))
    contract = load_coordinate_contract(str(first / "coordinate_contract.pt"))
    std = contract_iso_std(contract)
    assert torch.allclose(torch.as_tensor(contract["coord_std"]), torch.full((3,), std))
    assert (first / "canonical_reference.pdb").is_file()
    for name in ("coord_mean.pt", "coord_std.pt", "reference_frame.pt", "equilibrium_bonds.pt"):
        assert (first / name).is_file()

    # Iteration 1 inherits the contract unchanged through init_checkpoint_path.
    second = tmp_path / "it1"
    train_diffusion_model_v2(_generative(
        tmp_path, psf, dcd, second, init_checkpoint_path=str(first / "best_model.pt")))
    inherited = load_coordinate_contract(str(second / "coordinate_contract.pt"))
    for key in ("coord_mean", "coord_std", "reference_xyz"):
        assert torch.equal(torch.as_tensor(inherited[key]), torch.as_tensor(contract[key]))


def test_per_axis_original_contract_is_rejected():
    with pytest.raises(ValueError, match="isotropic"):
        contract_iso_std({"coord_std": torch.tensor([1.0, 2.0, 3.0])})


def test_autonoise_v2_generator_is_reproducible_and_physical(tmp_path):
    psf, dcd, top = _dataset(tmp_path)
    save = tmp_path / "model"
    generative = _generative(tmp_path, psf, dcd, save)
    train_diffusion_model_v2(generative)
    device = torch.device("cpu")
    model = build_enhanced_model(generative["model"], generative["enhanced"], top, device)
    model.load_state_dict(torch.load(save / "best_model.pt", map_location=device, weights_only=True))
    diffusion = EnhancedDiffusion(timesteps=10, device=device)
    assets = load_v2_sampling_assets(str(save), device)
    requests = [(1.0, 0), (3.0, 0), (1.0, 1), (3.0, 1), (3.0, 2)]
    kwargs = dict(max_batch_size=2, seed=7)
    a = generate_mixed_noise_v2(model, diffusion, requests, top.n_atoms, device, assets, generative["enhanced"], **kwargs)
    b = generate_mixed_noise_v2(model, diffusion, requests[::-1], top.n_atoms, device, assets, generative["enhanced"], **kwargs)
    assert a.shape == (5, top.n_atoms, 3) and np.isfinite(a).all()
    np.testing.assert_allclose(a, b[::-1], atol=1e-5)
    # Output is in physical nm around the training centroid, not normalized units.
    centroid = torch.load(save / "coord_mean.pt").numpy()
    np.testing.assert_allclose(a.mean(axis=1), np.repeat(centroid[None], 5, 0), atol=0.05)


def test_chirality_guidance_restores_mirrored_centres():
    from utils.diffusion_v2 import ChiralityGuidance
    full = md.load(
        str(EXAMPLES_DIR / "1.NANMA/NAMD_inputs/TOP_files/A.pdb"),
        top=str(EXAMPLES_DIR / "1.NANMA/NAMD_inputs/TOP_files/alad.psf"),
    )
    names = {"N": "NL", "CA": "CA", "C": "CRP", "O": "OR", "CB": "CB"}
    top = md.Topology()
    residue = top.add_residue("ALA", top.add_chain())
    for name in names:
        top.add_atom(name, md.element.get_by_symbol(name[0]), residue)
    src = [full.topology.select(f"name {names[n]}")[0] for n in names]
    ref = torch.as_tensor(full.xyz[0, src])
    ref = ref - ref.mean(0)
    guide = ChiralityGuidance(top, ref, length_scale_A=10.0, start_fraction=0.5)
    assert guide.centers.shape[0] == 1
    mirrored = ref.clone().unsqueeze(0)
    mirrored[..., 0] *= -1  # every CA centre inverted
    assert bool(guide.inverted(mirrored).all())
    fixed = guide(mirrored, 0.3)
    assert not bool(guide.inverted(fixed).any())
    ca, cb = guide.centers[:, 1], guide.centers[:, 3]
    before = (mirrored[0, cb] - mirrored[0, ca]).norm(dim=-1)
    after = (fixed[0, cb] - fixed[0, ca]).norm(dim=-1)
    assert torch.allclose(before, after, atol=1e-5)
    assert guide.active(0.3, final=False) and not guide.active(0.6, final=False)
    assert not guide.active(0.0, final=True)

    top.add_atom("HA", md.element.hydrogen, residue)
    with pytest.raises(ValueError, match="heavy-atom topologies"):
        ChiralityGuidance(top, torch.zeros(6, 3), length_scale_A=10.0)
