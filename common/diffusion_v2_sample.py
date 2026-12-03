"""Enhanced inference / sampling pipeline for Gen-COMPAS (``Generative.variant: enhanced``).

Separate from the original sampler (``common/diffusion_sample.py``, unchanged). Provides:
- Fast DDIM / DDPM / Heun sampling with configurable ``sampling_steps`` (default 50).
- Spherical variance-preserving collective exploration (``noise_schedule_mode: annealed``):
  when ``noise_scale > 1.0``, polymer/residue-correlated perturbations explore across
  conformational barriers during the global-fold window without norm explosion,
  followed by a clean deterministic refinement tail with direct Tweedie ``x0`` readout.
- Optional fast analytical local stereochemistry refinement (``geometry_refinement: true``)
  snapping 1-2 covalent bonds to empirical equilibrium lengths and removing non-bonded
  steric overlaps while preserving global conformation (< 0.05 A CA-RMSD shift).
- Proper SO(3) Kabsch orientation alignment to the training reference frame.
- Built-in structural quality & conformational diversity diagnostics saved as
  ``generation_diagnostics.json`` alongside the generated trajectory.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Mapping, Optional, Tuple

import mdtraj as md
import numpy as np
import torch
from tqdm import tqdm

from common.diffusion_v2_train import _setup_device, build_enhanced_model
from utils.diffusion_v2 import (
    EnhancedDiffusion,
    build_collective_smoother,
    kabsch_align_batch,
    local_geometry_refinement,
)
from utils.logger import get_logger
from utils.mdtraj_io import load_topology as quiet_md_load_topology

logger = get_logger(__name__)


def compute_generation_diagnostics(
    coords_nm: np.ndarray,
    topology: md.Topology,
    eq_bonds_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute physical quality and conformational diversity diagnostics on generated frames."""
    n_frames, n_atoms, _ = coords_nm.shape
    diag: Dict[str, Any] = {"num_samples": int(n_frames), "num_atoms": int(n_atoms)}

    # 1. Covalent bond-length accuracy (Angstroms)
    bond_pairs = None
    eq_lengths_A = None
    if eq_bonds_path and os.path.isfile(eq_bonds_path):
        blob = torch.load(eq_bonds_path, map_location="cpu", weights_only=True)
        bp = blob.get("bond_pairs")
        bl = blob.get("bond_lengths_nm")
        if bp is not None and len(bp) > 0:
            bond_pairs = bp.numpy()
            eq_lengths_A = bl.numpy() * 10.0

    if bond_pairs is None and hasattr(topology, "bonds") and topology.bonds:
        seen = set()
        plist = []
        for b in topology.bonds:
            i, j = int(b.atom1.index), int(b.atom2.index)
            if i != j:
                key = (min(i, j), max(i, j))
                if key not in seen:
                    seen.add(key)
                    plist.append(key)
        if plist:
            bond_pairs = np.asarray(plist, dtype=np.int64)

    if bond_pairs is not None and len(bond_pairs) > 0:
        d_bonds_A = (
            np.linalg.norm(
                coords_nm[:, bond_pairs[:, 0], :] - coords_nm[:, bond_pairs[:, 1], :], axis=-1
            )
            * 10.0
        )
        diag["bond_length_mean_A"] = round(float(d_bonds_A.mean()), 4)
        diag["bond_length_std_A"] = round(float(d_bonds_A.std()), 4)
        if eq_lengths_A is not None and len(eq_lengths_A) == len(bond_pairs):
            abs_err = np.abs(d_bonds_A - eq_lengths_A[None, :])
            diag["bond_length_mae_A"] = round(float(abs_err.mean()), 4)
            diag["bond_length_p95_A"] = round(float(np.percentile(abs_err, 95)), 4)
            diag["bond_outlier_gt_0p2A_pct"] = round(float((abs_err > 0.2).mean() * 100.0), 3)

    # 2. Non-bonded steric clash rate (< 1.5 A and < 2.0 A) on up to 500 sampled frames
    if n_atoms <= 1024 and n_frames > 0:
        sample_n = min(n_frames, 500)
        step_idx = np.linspace(0, n_frames - 1, sample_n, dtype=int)
        sub_A = coords_nm[step_idx] * 10.0
        excl = np.eye(n_atoms, dtype=bool)
        if bond_pairs is not None and len(bond_pairs) > 0:
            adj = [[] for _ in range(n_atoms)]
            for i, j in bond_pairs:
                excl[i, j] = excl[j, i] = True
                adj[i].append(j)
                adj[j].append(i)
            for c in range(n_atoms):
                nbrs = adj[c]
                for a_i in range(len(nbrs)):
                    for b_i in range(a_i + 1, len(nbrs)):
                        excl[nbrs[a_i], nbrs[b_i]] = excl[nbrs[b_i], nbrs[a_i]] = True
        upper = np.triu(~excl, k=1)

        clash_1p5_frames = 0
        clash_2p0_frames = 0
        total_clashes_1p5 = 0
        for frame in sub_A:
            diff = frame[:, None, :] - frame[None, :, :]
            dmat = np.linalg.norm(diff, axis=-1)
            d_nb = dmat[upper]
            c15 = int((d_nb < 1.5).sum())
            c20 = int((d_nb < 2.0).sum())
            if c15 > 0:
                clash_1p5_frames += 1
            if c20 > 0:
                clash_2p0_frames += 1
            total_clashes_1p5 += c15

        diag["clash_frames_lt_1p5A_pct"] = round(100.0 * clash_1p5_frames / sample_n, 2)
        diag["clash_frames_lt_2p0A_pct"] = round(100.0 * clash_2p0_frames / sample_n, 2)
        diag["mean_clash_pairs_lt_1p5A"] = round(total_clashes_1p5 / sample_n, 3)

    # 3. Conformational diversity: mean pairwise CA (or all-atom) RMSD over subset
    if n_frames >= 2:
        ca_idx = topology.select("name CA")
        sel = ca_idx if len(ca_idx) >= 3 else np.arange(n_atoms)
        div_n = min(n_frames, 100)
        div_idx = np.linspace(0, n_frames - 1, div_n, dtype=int)
        traj_div = md.Trajectory(coords_nm[div_idx], topology)
        pair_rmsds = []
        for i in range(0, div_n, max(1, div_n // 20)):
            r = md.rmsd(traj_div, traj_div, frame=i, atom_indices=sel) * 10.0
            pair_rmsds.append(r[r > 1e-6])
        if pair_rmsds:
            all_r = np.concatenate(pair_rmsds)
            if all_r.size > 0:
                diag["pairwise_rmsd_mean_A"] = round(float(all_r.mean()), 4)
                diag["pairwise_rmsd_std_A"] = round(float(all_r.std()), 4)

    return diag


def load_v2_sampling_assets(save_dir: str, device: torch.device) -> Dict[str, Any]:
    """Normalization, reference orientation and bond targets saved by the v2 trainer."""
    def _load(name):
        path = os.path.join(save_dir, name)
        return torch.load(path, map_location=device, weights_only=True) if os.path.isfile(path) else None

    mean, std = _load("coord_mean.pt"), _load("coord_std.pt")
    if mean is None or std is None:
        raise FileNotFoundError(f"coord_mean.pt/coord_std.pt not found next to the checkpoint in {save_dir}.")
    bonds = _load("equilibrium_bonds.pt") or {}
    return {
        "coord_mean": mean.view(1, 1, 3),
        "coord_std": std.view(1, 1, 3),
        "reference_frame": _load("reference_frame.pt"),
        "bond_pairs": bonds.get("bond_pairs"),
        "bond_lengths_nm": bonds.get("bond_lengths_nm"),
        "eq_bonds_path": os.path.join(save_dir, "equilibrium_bonds.pt"),
    }


def v2_sampler_settings(enhanced_cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """``EnhancedDiffusion.sample_batch`` keyword arguments from ``Generative.enhanced``."""
    return {
        "sampler": str(enhanced_cfg.get("sampler", "ddim")),
        "sampling_steps": enhanced_cfg.get("sampling_steps", 50),
        "ddim_eta": float(enhanced_cfg.get("ddim_eta", 1.0)),
        "noise_schedule_mode": str(enhanced_cfg.get("noise_schedule_mode", "annealed")),
        "refine_fraction": float(enhanced_cfg.get("refine_fraction", 0.25)),
        "refine_noise_scale": float(enhanced_cfg.get("refine_noise_scale", 0.0)),
        "collective_explore_gain": float(enhanced_cfg.get("collective_explore_gain", 2.0)),
        "use_bf16": bool(enhanced_cfg.get("use_bf16", True)),
    }


def build_chirality_guidance(topology, assets: Mapping[str, Any], enhanced_cfg: Mapping[str, Any]):
    """``ChiralityGuidance`` from ``Generative.enhanced.chirality_guidance*`` or ``None`` when disabled."""
    if not bool(enhanced_cfg.get("chirality_guidance", False)):
        return None
    ref = assets.get("reference_frame")
    if ref is None:
        raise FileNotFoundError("chirality_guidance needs reference_frame.pt next to the checkpoint.")
    from utils.diffusion_v2 import ChiralityGuidance
    std = assets["coord_std"].reshape(-1)
    return ChiralityGuidance(
        topology, ref, float(std[0]) * 10.0,
        start_fraction=float(enhanced_cfg.get("chirality_guidance_start", 0.4)),
        strength=float(enhanced_cfg.get("chirality_guidance_strength", 1.0)),
        apply_to_final=bool(enhanced_cfg.get("chirality_guidance_final", False)),
        device=ref.device,
    )


def finalize_v2_batch(
    x_norm: torch.Tensor,
    assets: Mapping[str, Any],
    angle_pairs: Optional[torch.Tensor],
    enhanced_cfg: Mapping[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(final_nm, raw_nm)``: unnormalized, aligned and optionally refined."""
    x_nm = x_norm * assets["coord_std"]
    ref = assets.get("reference_frame")
    if ref is not None and x_nm.shape[1] >= 3:
        x_nm = kabsch_align_batch(x_nm, ref)
    raw_nm = x_nm + assets["coord_mean"]
    if bool(enhanced_cfg.get("geometry_refinement", True)):
        x_nm = local_geometry_refinement(
            x_nm, assets.get("bond_pairs"), assets.get("bond_lengths_nm"),
            angle_pairs=angle_pairs, n_iters=int(enhanced_cfg.get("geometry_refinement_iters", 12)),
        )
        if ref is not None and x_nm.shape[1] >= 3:
            x_nm = kabsch_align_batch(x_nm, ref)
    return x_nm + assets["coord_mean"], raw_nm


def run_diffusion_inference_v2(config: Mapping[str, Any]) -> str:
    """Generate biomolecular conformations with the enhanced diffusion model."""
    start_time = time.time()
    device = _setup_device(config.get("device"))
    inference_cfg = config["inference"]
    model_cfg = config["model"]
    diff_cfg = config["diffusion"]
    enhanced_cfg = config.get("enhanced", {})

    output_path = str(inference_cfg["output"])
    if not output_path:
        raise ValueError("Generative.inference.output is required.")
    if not os.path.splitext(output_path)[1]:
        output_path += ".dcd"
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    num_samples = int(inference_cfg["num_samples"])
    noise_scale = float(inference_cfg["noise_scale"])
    sample_batch = int(inference_cfg.get("sample_batch", 100))
    if num_samples < 1 or sample_batch < 1:
        raise ValueError("num_samples and sample_batch must both be at least 1.")
    if not np.isfinite(noise_scale) or noise_scale < 0.0:
        raise ValueError("noise_scale must be finite and non-negative.")

    checkpoint_path = str(inference_cfg["checkpoint"])
    topology_path = config["data"].get("topology_path") or config["data"].get("psf_path")
    if not topology_path:
        raise ValueError("Generative.data.topology_path is required.")
    save_dir = os.path.dirname(os.path.abspath(checkpoint_path))

    coord_mean = torch.load(
        os.path.join(save_dir, "coord_mean.pt"), map_location=device, weights_only=True
    ).view(1, 1, 3)
    coord_std = torch.load(
        os.path.join(save_dir, "coord_std.pt"), map_location=device, weights_only=True
    ).view(1, 1, 3)

    ref_frame_path = os.path.join(save_dir, "reference_frame.pt")
    ref_frame_nm = (
        torch.load(ref_frame_path, map_location=device, weights_only=True)
        if os.path.isfile(ref_frame_path)
        else None
    )
    eq_bonds_path = os.path.join(save_dir, "equilibrium_bonds.pt")
    eq_bond_pairs = eq_bond_lengths_nm = None
    if os.path.isfile(eq_bonds_path):
        eq_blob = torch.load(eq_bonds_path, map_location=device, weights_only=True)
        eq_bond_pairs = eq_blob.get("bond_pairs")
        eq_bond_lengths_nm = eq_blob.get("bond_lengths_nm")

    topology = quiet_md_load_topology(str(topology_path))
    num_atoms = int(topology.n_atoms)

    from common.multigpu_sampling import V2SamplerPool, sampling_devices
    devices = sampling_devices(config)
    if devices:
        seed = int(inference_cfg.get("seed", config.get("random_seed", 42)))
        logger.info("Generating %d samples on %d GPUs (%s), noise_scale=%.3g, batch %d per GPU, seed %d+rank.",
                    num_samples, len(devices), ", ".join(devices), noise_scale, sample_batch, seed)
        with V2SamplerPool(config, devices) as pool:
            coords_nm, raw_nm = pool.sample(num_samples, noise_scale, sample_batch, seed)
        do_geom_refine = bool(enhanced_cfg.get("geometry_refinement", True))
        all_raw_coords = [torch.from_numpy(raw_nm)] if raw_nm is not None else []
        sampler = str(enhanced_cfg.get("sampler", "ddim"))
        sampling_steps = enhanced_cfg.get("sampling_steps", 50)
        noise_schedule_mode = str(enhanced_cfg.get("noise_schedule_mode", "annealed"))
        diagnostics_steps = sampling_steps if sampling_steps is not None else int(diff_cfg["timesteps"])
        return _save_v2_outputs(coords_nm, all_raw_coords, topology, output_path, eq_bonds_path, start_time,
                                num_samples, sampler, diagnostics_steps, noise_scale, noise_schedule_mode,
                                do_geom_refine)

    # Same seed as the multi-GPU path (which adds the rank).
    torch.manual_seed(int(inference_cfg.get("seed", config.get("random_seed", 42))))
    model = build_enhanced_model(model_cfg, enhanced_cfg, topology, device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()

    diffusion = EnhancedDiffusion(
        timesteps=int(diff_cfg["timesteps"]),
        beta_schedule=str(diff_cfg.get("beta_schedule", "cosine")),
        device=device,
        prediction_type=str(enhanced_cfg.get("prediction_type", "v")),
        zero_terminal_snr=bool(enhanced_cfg.get("zero_terminal_snr", True)),
        min_snr_gamma=float(enhanced_cfg.get("min_snr_gamma", 5.0)),
    )

    sampler = str(enhanced_cfg.get("sampler", "ddim"))
    sampling_steps = enhanced_cfg.get("sampling_steps", 50)
    ddim_eta = float(enhanced_cfg.get("ddim_eta", 1.0))
    noise_schedule_mode = str(enhanced_cfg.get("noise_schedule_mode", "annealed"))
    refine_fraction = float(enhanced_cfg.get("refine_fraction", 0.25))
    refine_noise_scale = float(enhanced_cfg.get("refine_noise_scale", 0.0))
    collective_sigma_res = float(enhanced_cfg.get("collective_sigma_res", 3.0))
    collective_explore_gain = float(enhanced_cfg.get("collective_explore_gain", 2.0))
    do_geom_refine = bool(enhanced_cfg.get("geometry_refinement", True))
    geom_refine_iters = int(enhanced_cfg.get("geometry_refinement_iters", 12))
    use_bf16 = bool(enhanced_cfg.get("use_bf16", True))

    collective_smoother = (
        build_collective_smoother(topology, sigma_res=collective_sigma_res, device=device)
        if (noise_scale > 1.0 and noise_schedule_mode.strip().lower() != "constant")
        else None
    )

    chirality_guide = build_chirality_guidance(
        topology, {"reference_frame": ref_frame_nm, "coord_std": coord_std}, enhanced_cfg)
    num_batches = (num_samples + sample_batch - 1) // sample_batch
    logger.info(
        "Generating %d samples (%d batches x %d) via enhanced %s (%s steps, "
        "noise_scale=%.3g, mode=%s, refine_frac=%.2f, geom_refine=%s).",
        num_samples,
        num_batches,
        sample_batch,
        sampler,
        sampling_steps if sampling_steps is not None else diffusion.timesteps,
        noise_scale,
        noise_schedule_mode,
        refine_fraction,
        do_geom_refine,
    )

    all_raw_coords = []
    all_final_coords = []
    for batch_idx in tqdm(range(num_batches), desc="Enhanced sampling", leave=False):
        cur_batch = min(sample_batch, num_samples - batch_idx * sample_batch)
        x_norm = diffusion.sample_batch(
            model,
            cur_batch,
            num_atoms,
            sampler=sampler,
            sampling_steps=sampling_steps,
            ddim_eta=ddim_eta,
            noise_scale=noise_scale,
            noise_schedule_mode=noise_schedule_mode,
            refine_fraction=refine_fraction,
            refine_noise_scale=refine_noise_scale,
            collective_smoother=collective_smoother,
            collective_explore_gain=collective_explore_gain,
            use_bf16=use_bf16,
            x0_guidance=chirality_guide,
        )
        # Unnormalize back to nm
        x_nm = x_norm * coord_std
        if ref_frame_nm is not None and num_atoms >= 3:
            x_nm = kabsch_align_batch(x_nm, ref_frame_nm)
        if do_geom_refine:
            all_raw_coords.append((x_nm + coord_mean).cpu())
            x_nm = local_geometry_refinement(
                x_nm,
                eq_bond_pairs,
                eq_bond_lengths_nm,
                angle_pairs=model.angle_pairs,
                n_iters=geom_refine_iters,
            )
            if ref_frame_nm is not None and num_atoms >= 3:
                x_nm = kabsch_align_batch(x_nm, ref_frame_nm)
        x_nm = x_nm + coord_mean
        all_final_coords.append(x_nm.cpu())

    coords_nm = torch.cat(all_final_coords, dim=0).numpy()
    return _save_v2_outputs(coords_nm, all_raw_coords, topology, output_path, eq_bonds_path, start_time,
                            num_samples, sampler,
                            sampling_steps if sampling_steps is not None else diffusion.timesteps,
                            noise_scale, noise_schedule_mode, do_geom_refine)


def _save_v2_outputs(coords_nm, all_raw_coords, topology, output_path, eq_bonds_path, start_time,
                     num_samples, sampler, sampling_steps, noise_scale, noise_schedule_mode, do_geom_refine):
    """Write the generated trajectory and ``generation_diagnostics.json``."""
    traj = md.Trajectory(xyz=coords_nm, topology=topology)
    suffix = os.path.splitext(output_path)[1].lower()
    if suffix == ".dcd":
        traj.save_dcd(output_path)
    elif suffix == ".pdb":
        traj.save_pdb(output_path)
    else:
        raise ValueError("Generative.inference.output must end in .dcd or .pdb.")

    elapsed = max(1e-6, time.time() - start_time)
    diagnostics = compute_generation_diagnostics(coords_nm, topology, eq_bonds_path=eq_bonds_path)
    if do_geom_refine and all_raw_coords:
        raw_nm = torch.cat(all_raw_coords, dim=0).numpy()
        raw_diag = compute_generation_diagnostics(raw_nm, topology, eq_bonds_path=eq_bonds_path)
        for key in (
            "bond_length_mae_A",
            "bond_length_p95_A",
            "bond_outlier_gt_0p2A_pct",
            "clash_frames_lt_1p5A_pct",
            "mean_clash_pairs_lt_1p5A",
        ):
            if key in raw_diag:
                diagnostics[f"raw_{key}"] = raw_diag[key]

    diagnostics["sampling_seconds"] = round(elapsed, 3)
    diagnostics["structures_per_second"] = round(num_samples / elapsed, 2)
    diagnostics["sampler"] = sampler
    diagnostics["sampling_steps"] = sampling_steps
    diagnostics["noise_scale"] = noise_scale
    diagnostics["noise_schedule_mode"] = noise_schedule_mode
    diagnostics["geometry_refinement"] = do_geom_refine

    diag_path = os.path.join(os.path.dirname(os.path.abspath(output_path)), "generation_diagnostics.json")
    with open(diag_path, "w", encoding="utf-8") as fh:
        json.dump(diagnostics, fh, indent=2)

    logger.info(
        "Saved %d structures to %s in %.2fs (%.1f struct/s) | bond_MAE=%s A (raw=%s A) | "
        "clash<1.5A=%s%% (raw=%s%%) | diversity=%s A",
        num_samples,
        output_path,
        elapsed,
        num_samples / elapsed,
        diagnostics.get("bond_length_mae_A", "n/a"),
        diagnostics.get("raw_bond_length_mae_A", diagnostics.get("bond_length_mae_A", "n/a")),
        diagnostics.get("clash_frames_lt_1p5A_pct", "n/a"),
        diagnostics.get("raw_clash_frames_lt_1p5A_pct", diagnostics.get("clash_frames_lt_1p5A_pct", "n/a")),
        diagnostics.get("pairwise_rmsd_mean_A", "n/a"),
    )
    return output_path
