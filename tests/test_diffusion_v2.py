"""Tests for the enhanced diffusion pipeline (the default ``Generative.variant``)."""

from __future__ import annotations

import json
from pathlib import Path

import mdtraj as md
import numpy as np
import pytest
import torch

from common.config import DEFAULT_CONFIG, deep_merge, resolve_iteration_config
from common.diffusion_v2_sample import compute_generation_diagnostics
from common.diffusion_v2_train import IsotropicProteinDataset, _sample_random_so3_matrices
from common.runner import run_step
from helper.config_helper import complete_config, validate_workflow_config
from utils.diffusion_v2 import (
    EnhancedDiffusion,
    build_collective_smoother,
    center_coords_v2,
    kabsch_align_batch,
    local_geometry_refinement,
    sample_collective_zero_com_noise,
    sample_zero_com_noise,
)
from utils.model_v2 import EnhancedDiffusionModel, batched_knn_indices

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = PROJECT_ROOT / "examples"


def _make_chiral_mini_topology() -> md.Topology:
    """Create a 2-residue 8-atom connected asymmetric topology for SE(3) tests."""
    top = md.Topology()
    chain = top.add_chain()
    r1 = top.add_residue("ALA", chain)
    r2 = top.add_residue("GLY", chain)
    a0 = top.add_atom("N", md.element.nitrogen, r1)
    a1 = top.add_atom("CA", md.element.carbon, r1)
    a2 = top.add_atom("CB", md.element.carbon, r1)
    a3 = top.add_atom("C", md.element.carbon, r1)
    a4 = top.add_atom("O", md.element.oxygen, r1)
    a5 = top.add_atom("N", md.element.nitrogen, r2)
    a6 = top.add_atom("CA", md.element.carbon, r2)
    a7 = top.add_atom("C", md.element.carbon, r2)
    for u, v in [(a0, a1), (a1, a2), (a1, a3), (a3, a4), (a3, a5), (a5, a6), (a6, a7)]:
        top.add_bond(u, v)
    return top


def test_enhanced_schedule_reaches_zero_terminal_snr_and_exact_v_invertibility():
    for sched in ("cosine", "linear"):
        diff = EnhancedDiffusion(timesteps=200, beta_schedule=sched, device="cpu")
        assert float(diff.sqrt_alphas_cumprod[-1]) < 1e-3
        assert float(diff.alphas_cumprod[0]) > 0.99

    diff = EnhancedDiffusion(timesteps=200, beta_schedule="cosine", device="cpu", prediction_type="v")
    torch.manual_seed(0)
    x0, _ = center_coords_v2(torch.randn(4, 12, 3))
    t = torch.tensor([0, 25, 100, 199], dtype=torch.long)
    x_noisy, noise, _ = diff.add_noise(x0, t)

    # Forward noisy samples and noise must be strictly zero-CoM
    assert torch.allclose(noise.mean(dim=1), torch.zeros(4, 3), atol=1e-5)
    assert torch.allclose(x_noisy.mean(dim=1), torch.zeros(4, 3), atol=1e-5)

    # Exact v_target inversion must recover x0 and noise cleanly
    v_target = diff.compute_v_target(x0, noise, t)
    x0_rec, eps_rec = diff.model_output_to_x0_and_eps(v_target, x_noisy, t)
    assert torch.allclose(x0_rec, x0, atol=1e-4)
    assert torch.allclose(eps_rec, noise, atol=1e-4)


def test_annealed_noise_scale_preserves_exploration_and_refines_tail():
    diff = EnhancedDiffusion(timesteps=200, device="cpu")
    # Mid/high noise keeps full exploration noise_scale
    assert diff._effective_noise_scale(150, 5.0, noise_schedule_mode="annealed", refine_fraction=0.15) == pytest.approx(5.0)
    assert diff._effective_noise_scale(40, 5.0, noise_schedule_mode="annealed", refine_fraction=0.15) == pytest.approx(5.0)
    # Refinement tail monotonically anneals down to refine_noise_scale
    s_mid = diff._effective_noise_scale(15, 5.0, noise_schedule_mode="annealed", refine_fraction=0.15, refine_noise_scale=0.0)
    s_end = diff._effective_noise_scale(0, 5.0, noise_schedule_mode="annealed", refine_fraction=0.15, refine_noise_scale=0.0)
    assert 0.0 < s_mid < 5.0
    assert s_end == pytest.approx(0.0)


def test_enhanced_model_is_se3_equivariant_and_zero_com():
    torch.manual_seed(123)
    top = _make_chiral_mini_topology()
    model = EnhancedDiffusionModel(
        num_atoms=top.n_atoms,
        topology=top,
        atom_types=[a.name for a in top.atoms],
        node_feature_dim=32,
        time_embedding_dim=32,
        hidden_dim=64,
        num_egnn_layers=2,
        num_gat_layers=1,
        residue_attn_heads=4,
        k_neighbors=4,
        num_rbf=16,
        dropout=0.0,
        se3_equivariant=True,
    ).eval()

    # Give non-zero weights to the zero-initialized coord/chiral heads so equivariance is non-trivial!
    for layer in model.egnn_layers:
        torch.nn.init.normal_(layer.coord_mlp[-1].weight, std=0.2)
        torch.nn.init.normal_(layer.chiral_mlp[-1].weight, std=0.2)

    x = torch.randn(3, top.n_atoms, 3)
    t = torch.tensor([10, 80, 180], dtype=torch.long)

    with torch.no_grad():
        out = model(x, t)
        # 1. Zero-CoM output
        assert torch.allclose(out.mean(dim=1), torch.zeros(3, 3), atol=1e-5)

        # 2. Translation invariance
        shift = torch.tensor([[[5.0, -3.2, 11.4]]])
        out_shift = model(x + shift, t)
        assert torch.allclose(out_shift, out, atol=1e-5)

        # 3. Exact SO(3) rotation equivariance: f(x R^T) == f(x) R^T
        rot = _sample_random_so3_matrices(3, x.device)
        x_rot = torch.bmm(x, rot.transpose(1, 2))
        out_rot = model(x_rot, t)
        expected = torch.bmm(out, rot.transpose(1, 2))
        assert torch.allclose(out_rot, expected, atol=1e-4)

        # 4. Chiral sensitivity (breaks reflection / mirror symmetry!)
        out_mirror = model(-x, t)
        # Pure O(3) model would satisfy f(-x) == -f(x); chiral SE(3) model must break it!
        assert not torch.allclose(out_mirror, -out, atol=1e-4)


def test_se3_long_range_update_is_equivariant_and_changes_output():
    torch.manual_seed(7)
    top = _make_chiral_mini_topology()
    kwargs = dict(
        num_atoms=top.n_atoms, topology=top, atom_types=[a.name for a in top.atoms],
        node_feature_dim=32, time_embedding_dim=32, hidden_dim=64, num_egnn_layers=2,
        num_gat_layers=1, residue_attn_heads=4, k_neighbors=4, num_rbf=16, dropout=0.0,
        se3_equivariant=True,
    )
    model = EnhancedDiffusionModel(**kwargs, se3_long_range=True).eval()
    # Without the flag the module is absent, so older SE(3) checkpoints still load.
    assert not hasattr(EnhancedDiffusionModel(**kwargs).eval(), "long_range_out")
    for block in (model.long_range_mid, model.long_range_out):
        torch.nn.init.normal_(block.weight_mlp[-1].weight, std=0.3)

    x = torch.randn(3, top.n_atoms, 3)
    t = torch.tensor([5, 90, 190], dtype=torch.long)
    with torch.no_grad():
        out = model(x, t)
        assert out.abs().max() > 1e-3
        assert torch.allclose(out.mean(dim=1), torch.zeros(3, 3), atol=1e-5)
        assert torch.allclose(model(x + torch.tensor([[[2.0, -7.0, 4.5]]]), t), out, atol=1e-5)
        rot = _sample_random_so3_matrices(3, x.device)
        out_rot = model(torch.bmm(x, rot.transpose(1, 2)), t)
        assert torch.allclose(out_rot, torch.bmm(out, rot.transpose(1, 2)), atol=1e-4)


def test_x0_skip_prediction_round_trip_and_loss():
    diff = EnhancedDiffusion(timesteps=200, beta_schedule="cosine", device="cpu", prediction_type="x0_skip")
    torch.manual_seed(1)
    x0, _ = center_coords_v2(torch.randn(4, 12, 3))
    t = torch.tensor([0, 25, 100, 199], dtype=torch.long)
    x_noisy, noise, _ = diff.add_noise(x0, t)
    alpha = diff.sqrt_alphas_cumprod[t].view(-1, 1, 1)
    exact = x0 - alpha * x_noisy  # the correction a perfect x0_skip model returns
    x0_rec, eps_rec = diff.model_output_to_x0_and_eps(exact, x_noisy, t)
    assert torch.allclose(x0_rec, x0, atol=1e-4)
    assert torch.allclose(eps_rec[1:], noise[1:], atol=1e-3)  # t=0 has sigma ~ 0
    loss, metrics = diff.compute_training_loss(exact, x0, x_noisy, noise, t, bond_loss_weight=0.0,
                                               local_dist_loss_weight=0.0, clash_loss_weight=0.0)
    assert metrics["diff"] < 1e-8
    worse, _ = diff.compute_training_loss(exact + 0.1, x0, x_noisy, noise, t, bond_loss_weight=0.0,
                                          local_dist_loss_weight=0.0, clash_loss_weight=0.0)
    assert float(worse) > float(loss)


def test_isotropic_dataset_preserves_euclidean_distance_ratios(tmp_path: Path):
    top = _make_chiral_mini_topology()
    # Elongated coordinates along Y (10x anisotropy)
    rng = np.random.default_rng(0)
    xyz = np.zeros((10, top.n_atoms, 3), dtype=np.float32)
    xyz[:, :, 0] = rng.normal(0.0, 0.05, size=(10, top.n_atoms))
    xyz[:, :, 1] = np.linspace(0.0, 1.5, top.n_atoms)[None, :] + rng.normal(0.0, 0.02, size=(10, top.n_atoms))
    xyz[:, :, 2] = rng.normal(0.0, 0.05, size=(10, top.n_atoms))
    traj = md.Trajectory(xyz, top)
    top_path = tmp_path / "mini.pdb"
    dcd_path = tmp_path / "mini.dcd"
    traj[0].save_pdb(str(top_path))
    traj.save_dcd(str(dcd_path))

    ds = IsotropicProteinDataset(str(top_path), str(dcd_path))
    _, std = ds.get_normalization_constants()
    assert std[0].item() == pytest.approx(std[1].item())
    assert std[1].item() == pytest.approx(std[2].item())

    # Relative pairwise distances before vs after normalization must be identical!
    d_raw = torch.cdist(torch.tensor(traj.xyz[0]), torch.tensor(traj.xyz[0]))
    d_norm = torch.cdist(ds[0]["coords"], ds[0]["coords"])
    assert torch.allclose(d_norm * std[0], d_raw, atol=1e-4)


def test_kabsch_align_batch_recovers_proper_rotation():
    torch.manual_seed(7)
    ref = torch.randn(10, 3)
    rot = _sample_random_so3_matrices(4, ref.device)
    mobile = torch.bmm(ref.unsqueeze(0).expand(4, -1, -1), rot.transpose(1, 2)) + 3.5
    aligned = kabsch_align_batch(mobile, ref)
    assert torch.allclose(aligned, ref.unsqueeze(0).expand(4, -1, -1), atol=1e-4)


def test_enhanced_variant_runner_end_to_end_and_samplers(tmp_path: Path):
    """End-to-end test of train_diffusion + sample_diffusion with Generative.variant='enhanced'."""
    nanma_psf = EXAMPLES_DIR / "1.NANMA/NAMD_inputs/TOP_files/alad_heavy.psf"
    top = md.load_psf(str(nanma_psf))
    a_full = md.load(
        str(EXAMPLES_DIR / "1.NANMA/NAMD_inputs/TOP_files/A.pdb"),
        top=str(EXAMPLES_DIR / "1.NANMA/NAMD_inputs/TOP_files/alad.psf"),
    )
    heavy_idx = a_full.topology.select("not element H")
    base_xyz = a_full.xyz[0, heavy_idx, :]

    rng = np.random.default_rng(42)
    frames = np.stack(
        [base_xyz + rng.normal(0.0, 0.015, size=base_xyz.shape) for _ in range(24)],
        axis=0,
    ).astype(np.float32)
    dcd_path = tmp_path / "train.dcd"
    md.Trajectory(frames, top).save_dcd(str(dcd_path))

    cfg = deep_merge(
        DEFAULT_CONFIG,
        {
            "Workflow": {
                "root_dir": str(tmp_path / "runs"),
                "initial_diffusion_data": {
                    "dcd_path": str(dcd_path),
                    "topology_path": str(nanma_psf),
                },
            },
            "Generative": {
                "variant": "enhanced",
                "device": "cpu",
                "model": {
                    "node_feature_dim": 32,
                    "time_embedding_dim": 32,
                    "hidden_dim": 64,
                    "num_schnet_layers": 2,
                    "num_gat_layers": 1,
                    "residue_attn_heads": 4,
                    "k_neighbors": 6,
                },
                "diffusion": {"timesteps": 20, "beta_schedule": "cosine"},
                "training": {
                    "epochs": 2,
                    "batch_size": 8,
                    "lr": 1e-3,
                    "num_workers": 0,
                    "save_interval": 2,
                },
                "inference": {
                    "num_samples": 6,
                    "sample_batch": 3,
                    "noise_scale": 1.5,
                },
                "enhanced": {
                    "use_bf16": False,
                    "sampler": "ddim",
                    "sampling_steps": 10,
                    "noise_schedule_mode": "annealed",
                    "refine_fraction": 0.2,
                },
            },
            "RiteWeight": {"io": {"topology": str(nanma_psf)}},
        },
    )
    resolved = resolve_iteration_config(cfg, 0)
    train_res = run_step("train_diffusion", resolved)
    assert Path(train_res["best_model"]).is_file()
    assert Path(train_res["final_model"]).is_file()
    assert (Path(resolved["Generative"]["save_dir"]) / "diffusion_v2_meta.json").is_file()

    # Test all three samplers (ddim, ddpm, heun)
    for sampler in ("ddim", "ddpm", "heun"):
        resolved["Generative"]["enhanced"]["sampler"] = sampler
        resolved["Generative"]["enhanced"]["sampling_steps"] = 20 if sampler == "ddpm" else 8
        resolved["Generative"]["inference"]["noise_scale"] = 0.0 if sampler == "heun" else 1.5
        out_dcd = run_step("sample_diffusion", resolved)
        assert Path(out_dcd).is_file()
        gen_traj = md.load(out_dcd, top=str(nanma_psf))
        assert gen_traj.n_frames == 6
        assert np.all(np.isfinite(gen_traj.xyz))

    diag_path = Path(resolved["Generative"]["inference"]["output"]).parent / "generation_diagnostics.json"
    assert diag_path.is_file()
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    assert diag["num_samples"] == 6
    assert "bond_length_mae_A" in diag


def test_collective_smoother_and_geometry_refinement():
    top = _make_chiral_mini_topology()
    smoother = build_collective_smoother(top, sigma_res=2.0, device=torch.device("cpu"))
    torch.manual_seed(0)
    z = sample_collective_zero_com_noise((4, top.n_atoms, 3), smoother, corr_fraction=0.8, device=torch.device("cpu"))
    assert z.shape == (4, top.n_atoms, 3)
    assert torch.allclose(z.mean(dim=1), torch.zeros(4, 3), atol=1e-5)
    rms = torch.sqrt((z * z).mean(dim=(1, 2)))
    assert torch.allclose(rms, torch.ones(4), atol=1e-4)

    # Stretch a bond and create a non-bonded steric overlap, verify refinement resolves both
    coords = torch.tensor(
        [[
            [0.00, 0.00, 0.00],  # 0: N
            [0.25, 0.00, 0.00],  # 1: CA (stretched bond 0-1: 0.25 nm vs eq 0.15 nm)
            [0.25, 0.15, 0.00],  # 2: CB
            [0.40, 0.00, 0.00],  # 3: C
            [0.40, 0.12, 0.00],  # 4: O
            [0.54, 0.00, 0.00],  # 5: N2
            [0.68, 0.00, 0.00],  # 6: CA2
            [0.05, 0.02, 0.00],  # 7: C2 (severe steric clash with atom 0: 0.054 nm!)
        ]],
        dtype=torch.float32,
    )
    bp = torch.tensor([[0, 1], [1, 2], [1, 3], [3, 4], [3, 5], [5, 6]], dtype=torch.long)
    eq_bl = torch.tensor([0.15, 0.15, 0.15, 0.12, 0.14, 0.15], dtype=torch.float32)
    refined = local_geometry_refinement(coords, bp, eq_bl, n_iters=20, clash_cutoff_nm=0.22)
    d01_after = float(torch.linalg.norm(refined[0, 1] - refined[0, 0]))
    d07_after = float(torch.linalg.norm(refined[0, 7] - refined[0, 0]))
    assert abs(d01_after - 0.15) < 0.02
    assert d07_after > 0.15


def test_config_helper_validates_generative_variant():
    valid_cfg = complete_config(
        {
            "Workflow": {
                "md_engine": "openmm",
                "initial_diffusion_data": {
                    "dcd_path": "/data/init.dcd",
                    "topology_path": "/data/init.psf",
                },
                "run_fel": False,
            },
            "Generative": {"variant": "enhanced"},
            "Occupancy": {"topology_file": "/data/h.psf", "pdb_file": "/data/h.pdb"},
            "OpenMM": {"input_mode": "namd_templates", "template_path": "/data/NAMD_inputs"},
            "RiteWeight": {"io": {"topology": "/data/h.psf"}, "committor_labels": {"enabled": False}},
        }
    )
    assert validate_workflow_config(valid_cfg) == []

    bad_cfg = complete_config({"Generative": {"variant": "unknown_v9"}})
    errors = validate_workflow_config(bad_cfg)
    assert any("Generative.variant" in err for err in errors)


def test_enhanced_diffusion_is_the_hidden_default_and_original_is_explicit():
    from common.config import DEFAULT_CONFIG, generative_variant_banner, generative_variant_name

    assert "variant" not in DEFAULT_CONFIG["Generative"]
    assert generative_variant_name({"Generative": {}}) == "enhanced"
    assert generative_variant_name({"Generative": {"variant": None}}) == "enhanced"
    assert "NEW enhanced diffusion" in generative_variant_banner({"Generative": {}})
    legacy = {"Generative": {"variant": "original"}}
    assert generative_variant_name(legacy) == "original"
    assert "LEGACY original diffusion" in generative_variant_banner(legacy)
