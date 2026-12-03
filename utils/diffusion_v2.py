"""Enhanced zero-CoM diffusion process for biomolecular conformational sampling.

Differences from the original ``utils/diffusion.py`` (unchanged):
- True zero-terminal-SNR cosine schedule (no premature ``beta <= 0.02`` truncation).
- Strict zero-center-of-mass (zero-CoM) Gaussian noise projection with variance
  preservation in both forward noising and reverse sampling.
- ``v``-prediction parameterization with floored Min-SNR-gamma loss weighting
  (preserving strong gradient signal at low-noise fine-geometry timesteps).
- SNR-gated physics-aware geometry losses (covalent bond lengths, 1-3 bond-angle
  distances, local pairwise distances, and non-bonded steric clash hinge).
- Fast DDIM, stochastic DDPM, and 2nd-order Heun samplers featuring
  **spherical variance-preserving collective exploration**: when
  ``noise_scale > 1.0``, excess exploration uses polymer/residue-correlated
  collective perturbations mixed on the unit-variance hypersphere during the
  global-fold decision window (moving residues coherently while keeping the
  per-step noise norm bounded), followed by a clean deterministic refinement tail
  ending with a direct Tweedie ``x0`` readout.
- Optional lightweight analytical local stereochemistry projection
  (``local_geometry_refinement``) snapping 1-2 covalent bonds to empirical
  equilibrium lengths and resolving non-bonded steric overlaps with small
  changes to the global CA conformation.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def center_coords_v2(coords: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Subtract the per-structure center of mass along the atom dimension."""
    mean = coords.mean(dim=-2, keepdim=True)
    return coords - mean, mean


def sample_zero_com_noise(
    shape: Tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample isotropic Gaussian noise projected onto the zero-CoM subspace.

    Rescales by ``sqrt(N / (N - 1))`` when ``N > 1`` so each atom retains exact
    unit marginal variance after subtracting the mean.
    """
    noise = torch.randn(shape, device=device, dtype=dtype)
    n_atoms = shape[-2]
    if n_atoms > 1:
        noise = noise - noise.mean(dim=-2, keepdim=True)
        noise = noise * math.sqrt(n_atoms / (n_atoms - 1.0))
    return noise


def kabsch_align_batch(
    mobile: torch.Tensor,
    reference: torch.Tensor,
) -> torch.Tensor:
    """Proper SO(3) Kabsch-align a batch of structures ``[B, N, 3]`` to ``reference [N, 3]``."""
    mob_c, _ = center_coords_v2(mobile.float())
    ref_c, ref_mean = center_coords_v2(reference.float())
    if ref_c.ndim == 2:
        ref_c = ref_c.unsqueeze(0).expand_as(mob_c)
        ref_mean = ref_mean.unsqueeze(0)

    cov = torch.bmm(mob_c.transpose(1, 2), ref_c)
    u, _, vh = torch.linalg.svd(cov)
    det = torch.linalg.det(torch.bmm(vh.transpose(1, 2), u.transpose(1, 2)))
    sign = torch.ones((mobile.shape[0], 3), device=mobile.device, dtype=torch.float32)
    sign[:, 2] = torch.where(det < 0, -1.0, 1.0)
    rot = torch.bmm(vh.transpose(1, 2) * sign.unsqueeze(1), u.transpose(1, 2))
    aligned = torch.bmm(mob_c, rot.transpose(1, 2)) + ref_mean
    return aligned.to(mobile.dtype)


def build_collective_smoother(
    topology,
    *,
    sigma_res: float = 3.0,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Build a memory-efficient polymer/residue-level Gaussian smoothing operator.

    Returns ``(L, residue_indices)`` where:
    - For multi-residue biomolecules (``n_residues > 1``): ``L`` has shape
      ``[R, R]`` and ``residue_indices`` has shape ``[N]`` mapping each atom to
      its residue. Memory is ``O(R^2)``, staying tiny even for 10,000+ atoms.
    - For single-residue / small molecules (``n_residues <= 1``): ``L`` has
      shape ``[N, N]`` built from 2-hop covalent bond graph diffusion and
      ``residue_indices`` is ``None``.
    """
    n_atoms = int(topology.n_atoms)
    n_res = int(topology.n_residues)
    if n_res <= 1:
        adj = torch.eye(n_atoms, dtype=torch.float32)
        if hasattr(topology, "bonds") and topology.bonds:
            for b in topology.bonds:
                i, j = int(b.atom1.index), int(b.atom2.index)
                if 0 <= i < n_atoms and 0 <= j < n_atoms:
                    adj[i, j] = 1.0
                    adj[j, i] = 1.0
        p = adj / adj.sum(dim=1, keepdim=True).clamp_min(1.0)
        mat = p @ p
        mat = mat - mat.mean(dim=0, keepdim=True)
        mat = mat / torch.linalg.norm(mat, dim=1, keepdim=True).clamp_min(1e-6)
        return mat.to(device), None

    res_chains = torch.tensor([r.chain.index for r in topology.residues], dtype=torch.long)
    res_ids = torch.arange(n_res, dtype=torch.float32)
    same_chain = res_chains.unsqueeze(1) == res_chains.unsqueeze(0)
    dist_res = (res_ids.unsqueeze(1) - res_ids.unsqueeze(0)).abs()
    mat = torch.exp(-0.5 * (dist_res / max(0.5, float(sigma_res))) ** 2) * same_chain.float()
    mat = mat - mat.mean(dim=0, keepdim=True)
    mat = mat / torch.linalg.norm(mat, dim=1, keepdim=True).clamp_min(1e-6)
    atom_res_idx = torch.tensor([a.residue.index for a in topology.atoms], dtype=torch.long)
    return mat.to(device), atom_res_idx.to(device)


def sample_collective_zero_com_noise(
    shape: Tuple[int, ...],
    smoother: Tuple[torch.Tensor, Optional[torch.Tensor]],
    *,
    corr_fraction: float = 0.80,
    device: torch.device,
) -> torch.Tensor:
    """Sample unit-RMS zero-CoM noise combining collective polymer modes & isotropic noise."""
    b_size, n_atoms, _ = shape
    mat, atom_res_idx = smoother
    if atom_res_idx is not None:
        n_res = mat.shape[0]
        z_res_raw = torch.randn((b_size, n_res, 3), device=device, dtype=torch.float32)
        z_res = torch.einsum("ij,bjk->bik", mat, z_res_raw)
        z_corr = z_res[:, atom_res_idx, :]
    else:
        z_raw = torch.randn(shape, device=device, dtype=torch.float32)
        z_corr = torch.einsum("ij,bjk->bik", mat, z_raw)

    z_corr, _ = center_coords_v2(z_corr)
    rms = torch.sqrt((z_corr * z_corr).mean(dim=(1, 2), keepdim=True).clamp_min(1e-8))
    z_corr = z_corr / rms

    w = float(max(0.0, min(1.0, corr_fraction)))
    if w >= 1.0:
        return z_corr
    z_ind = sample_zero_com_noise(shape, device=device, dtype=torch.float32)
    z_mix = math.sqrt(w) * z_corr + math.sqrt(1.0 - w) * z_ind
    z_mix, _ = center_coords_v2(z_mix)
    rms_mix = torch.sqrt((z_mix * z_mix).mean(dim=(1, 2), keepdim=True).clamp_min(1e-8))
    return z_mix / rms_mix


def local_geometry_refinement(
    coords_nm: torch.Tensor,
    bond_pairs: Optional[torch.Tensor],
    eq_bond_lengths_nm: Optional[torch.Tensor],
    angle_pairs: Optional[torch.Tensor] = None,
    *,
    n_iters: int = 12,
    clash_cutoff_nm: float = 0.22,
    bond_step: float = 0.45,
    clash_step: float = 0.25,
) -> torch.Tensor:
    """Fast analytical local stereochemistry projection (1-2 bonds + steric clashes).

    Acts strictly on covalent bond lengths (using empirical equilibrium lengths
    measured from the training trajectory) and non-bonded overlaps below
    ``clash_cutoff_nm`` (excluding 1-2 and 1-3 pairs). Preserves global
    conformation (typical CA-RMSD shift < 0.05 A) while eliminating bond
    outliers and steric clashes before downstream MD/TMD.
    """
    if n_iters <= 0 or coords_nm.numel() == 0:
        return coords_nm

    device = coords_nm.device
    x = coords_nm.float().clone()
    b_size, n_atoms, _ = x.shape

    has_bonds = (
        bond_pairs is not None
        and eq_bond_lengths_nm is not None
        and bond_pairs.numel() > 0
        and eq_bond_lengths_nm.numel() > 0
    )
    if has_bonds:
        bp = bond_pairs.to(device).long()
        if bp.ndim == 2 and bp.shape[0] == 2 and bp.shape[1] != 2:
            bp = bp.t().contiguous()
        i_b = bp[:, 0]
        j_b = bp[:, 1]
        d0 = eq_bond_lengths_nm.to(device).float().view(1, -1)
    else:
        bp = None
        i_b = j_b = d0 = None

    # Build non-bonded upper-triangle index list for moderate systems (N <= 1024);
    # for larger systems (N > 1024), build a vectorized GPU exclusion table [N, max_excl] for chunked k-NN.
    nb_i = nb_j = None
    excl_table = None
    if n_atoms <= 1024:
        excl = torch.eye(n_atoms, dtype=torch.bool, device=device)
        if bp is not None and bp.numel() > 0:
            excl[bp[:, 0], bp[:, 1]] = True
            excl[bp[:, 1], bp[:, 0]] = True
        if angle_pairs is not None and angle_pairs.numel() > 0:
            ap = angle_pairs.to(device).long()
            if ap.ndim == 2 and ap.shape[0] == 2 and ap.shape[1] != 2:
                ap = ap.t().contiguous()
            excl[ap[:, 0], ap[:, 1]] = True
            excl[ap[:, 1], ap[:, 0]] = True
        nb_i, nb_j = torch.where(torch.triu(~excl, diagonal=1))
    else:
        excl_adj: list[list[int]] = [[idx] for idx in range(n_atoms)]
        if bp is not None:
            for u, v in bp.cpu().tolist():
                excl_adj[u].append(v)
                excl_adj[v].append(u)
        if angle_pairs is not None and angle_pairs.numel() > 0:
            ap = angle_pairs.long()
            if ap.ndim == 2 and ap.shape[0] == 2 and ap.shape[1] != 2:
                ap = ap.t().contiguous()
            for u, v in ap.cpu().tolist():
                excl_adj[u].append(v)
                excl_adj[v].append(u)
        max_e = max(len(lst) for lst in excl_adj)
        excl_arr = torch.full((n_atoms, max_e), -1, dtype=torch.long)
        for idx, lst in enumerate(excl_adj):
            uniq = sorted(set(lst))
            excl_arr[idx, : len(uniq)] = torch.tensor(uniq, dtype=torch.long)
        excl_table = excl_arr.to(device)

    for _ in range(int(n_iters)):
        disp = torch.zeros_like(x)
        counts = torch.zeros((b_size, n_atoms, 1), device=device, dtype=torch.float32)

        if has_bonds:
            rij = x[:, j_b] - x[:, i_b]
            dist = torch.linalg.norm(rij, dim=-1).clamp_min(1e-6)
            err = dist - d0
            delta = (0.5 * bond_step * err / dist).unsqueeze(-1) * rij
            disp.scatter_add_(1, i_b.view(1, -1, 1).expand_as(delta), delta)
            disp.scatter_add_(1, j_b.view(1, -1, 1).expand_as(delta), -delta)
            ones = torch.ones((b_size, len(i_b), 1), device=device, dtype=torch.float32)
            counts.scatter_add_(1, i_b.view(1, -1, 1).expand_as(ones), ones)
            counts.scatter_add_(1, j_b.view(1, -1, 1).expand_as(ones), ones)

        if nb_i is not None and nb_i.numel() > 0:
            rij_nb = x[:, nb_j] - x[:, nb_i]
            dist_nb = torch.linalg.norm(rij_nb, dim=-1).clamp_min(1e-6)
            overlap = (clash_cutoff_nm - dist_nb).clamp_min(0.0)
            if (overlap > 0).any():
                push = (0.5 * clash_step * overlap / dist_nb).unsqueeze(-1) * rij_nb
                disp.scatter_add_(1, nb_i.view(1, -1, 1).expand_as(push), -push)
                disp.scatter_add_(1, nb_j.view(1, -1, 1).expand_as(push), push)
        elif excl_table is not None:
            k_check = min(16, n_atoms - 1)
            for start in range(0, n_atoms, 512):
                end = min(start + 512, n_atoms)
                d_chunk = torch.cdist(x[:, start:end, :], x)
                ar = torch.arange(end - start, device=device)
                d_chunk[:, ar, ar + start] = float("inf")
                d_vals, nbrs = torch.topk(d_chunk, k_check, dim=-1, largest=False)
                if (d_vals < clash_cutoff_nm).any():
                    # Vectorized 1-2/1-3 exclusion check on GPU: [1, chunk, 1, max_e] == [B, chunk, K, 1]
                    is_excl = (nbrs.unsqueeze(-1) == excl_table[start:end].view(1, end - start, 1, -1)).any(dim=-1)
                    valid = (d_vals < clash_cutoff_nm) & (~is_excl)
                    overlap = (clash_cutoff_nm - d_vals).clamp_min(0.0) * valid.float()
                    if (overlap > 0).any():
                        x_nbr = torch.gather(
                            x,
                            1,
                            nbrs.reshape(b_size, -1).unsqueeze(-1).expand(-1, -1, 3),
                        ).view(b_size, end - start, k_check, 3)
                        rij_c = x_nbr - x[:, start:end, :].unsqueeze(2)
                        dist_c = d_vals.clamp_min(1e-6)
                        push_c = ((0.5 * clash_step * overlap / dist_c).unsqueeze(-1) * rij_c).sum(dim=2)
                        disp[:, start:end, :] -= push_c

        x = x + disp / counts.clamp_min(1.0)
        x, _ = center_coords_v2(x)

    return x.to(coords_nm.dtype)


_BACKBONE_NAMES = frozenset({"N", "CA", "C", "O", "OXT", "OT1", "OT2", "HA", "H", "HN"})


class ChiralityGuidance:
    """Sampling-time CA chirality guidance by x0 projection.

    During the late denoising steps the predicted clean structure ``x0`` is
    checked for inverted CA centres (signed volume of ``N-CA, C-CA, CB-CA``
    compared with the training reference). For each inverted residue the whole
    side chain is rigidly rotated about CA so CB moves onto the ideal L-amino
    acid CB direction built from N, CA, C. A proper rotation keeps the side
    chain's internal geometry (including Ile/Thr CB chirality); the remaining
    denoising steps then let the model relax the side chain consistently. For
    proline only CB is moved (CG/CD are ring-bonded to N).
    """

    def __init__(self, topology, reference_frame: torch.Tensor, length_scale_A: float, *,
                 start_fraction: float = 0.4, strength: float = 1.0, apply_to_final: bool = False,
                 device: Optional[torch.device] = None):
        def is_hydrogen(atom) -> bool:
            symbol = getattr(atom.element, "symbol", None)
            return symbol == "H" if symbol else atom.name.upper().startswith("H")

        hydrogens = sum(is_hydrogen(a) for a in topology.atoms)
        if hydrogens:
            # The rigid side-chain rotation does not move hydrogens or rebuild HA.
            raise ValueError(
                f"Generative.enhanced.chirality_guidance supports heavy-atom topologies only; "
                f"this topology has {hydrogens} hydrogen atoms."
            )
        centers, sides = [], []
        for residue in topology.residues:
            atoms = {a.name: a.index for a in residue.atoms}
            if not all(n in atoms for n in ("N", "CA", "C", "CB")):
                continue
            if residue.name in ("PRO", "HYP"):
                side = [atoms["CB"]]
            else:
                side = [a.index for a in residue.atoms if a.name not in _BACKBONE_NAMES]
                side = [atoms["CB"]] + [i for i in side if i != atoms["CB"]]
            centers.append([atoms["N"], atoms["CA"], atoms["C"], atoms["CB"]])
            sides.append(side)
        device = device or reference_frame.device
        self.device = device
        self.centers = torch.as_tensor(centers, dtype=torch.long, device=device).reshape(-1, 4)
        width = max((len(s) for s in sides), default=1)
        side_idx = torch.zeros((len(sides), width), dtype=torch.long)
        side_mask = torch.zeros((len(sides), width), dtype=torch.bool)
        for k, s in enumerate(sides):
            side_idx[k, : len(s)] = torch.as_tensor(s)
            side_mask[k, : len(s)] = True
        self.side_idx = side_idx.to(device)
        self.side_mask = side_mask.to(device)
        self.length_scale_A = float(length_scale_A)
        self.start_fraction = float(start_fraction)
        self.strength = float(max(0.0, min(1.0, strength)))
        self.apply_to_final = bool(apply_to_final)
        ref = reference_frame.to(device).float()
        ref = ref.unsqueeze(0) if ref.ndim == 2 else ref
        self.sign = torch.sign(self.volumes(ref))[0]
        if self.centers.numel() and bool((self.sign == 0).any()):
            raise ValueError("Reference frame has degenerate CA chirality.")
        self.reset_stats()

    def reset_stats(self) -> None:
        self.stats: Dict[float, list] = {}

    def volumes(self, x: torch.Tensor) -> torch.Tensor:
        n, ca, c, cb = (x[:, self.centers[:, k]] for k in range(4))
        return (torch.cross(n - ca, c - ca, dim=-1) * (cb - ca)).sum(-1)

    def inverted(self, x: torch.Tensor) -> torch.Tensor:
        return self.volumes(x) * self.sign.view(1, -1) < 0

    def active(self, frac: float, final: bool) -> bool:
        if self.centers.numel() == 0 or self.strength <= 0.0:
            return False
        return self.apply_to_final if final else frac <= self.start_fraction

    @torch.no_grad()
    def __call__(self, x0: torch.Tensor, frac: float = 0.0) -> torch.Tensor:
        x = x0.float()
        bad = self.inverted(x)  # [B, M]
        self.stats.setdefault(round(float(frac), 4), []).append(float(bad.float().mean().item()))
        if not bool(bad.any()):
            return x0
        b_idx, m_idx = torch.where(bad)
        cen = self.centers[m_idx]  # [K, 4]
        n, ca, c, cb = (x[b_idx, cen[:, k]] for k in range(4))  # [K, 3]
        s = self.length_scale_A
        bv, cv = (ca - n) * s, (c - ca) * s
        av = torch.cross(bv, cv, dim=-1)
        ideal = -0.58273431 * av + 0.56802827 * bv - 0.54067466 * cv  # Å, CB - CA direction (L)
        u = F.normalize(cb - ca, dim=-1)
        w = F.normalize(ideal, dim=-1)
        axis = torch.cross(u, w, dim=-1)
        sin_t = axis.norm(dim=-1)
        cos_t = (u * w).sum(-1).clamp(-1.0, 1.0)
        theta = torch.atan2(sin_t, cos_t) * self.strength
        # Antiparallel fallback: any axis perpendicular to u.
        fallback = F.normalize(torch.cross(u, torch.tensor([1.0, 0.0, 0.0], device=x.device).expand_as(u), dim=-1)
                               + 1e-3 * torch.cross(u, torch.tensor([0.0, 1.0, 0.0], device=x.device).expand_as(u), dim=-1), dim=-1)
        k_axis = torch.where((sin_t > 1e-6).unsqueeze(-1), axis / sin_t.clamp_min(1e-12).unsqueeze(-1), fallback)
        sidx = self.side_idx[m_idx]  # [K, W]
        smask = self.side_mask[m_idx]
        p = x[b_idx.unsqueeze(-1), sidx] - ca.unsqueeze(1)  # [K, W, 3]
        kk = k_axis.unsqueeze(1)
        ct, st = torch.cos(theta).view(-1, 1, 1), torch.sin(theta).view(-1, 1, 1)
        rotated = p * ct + torch.cross(kk.expand_as(p), p, dim=-1) * st + kk * (kk * p).sum(-1, keepdim=True) * (1 - ct)
        new = rotated + ca.unsqueeze(1)
        out = x.clone()
        flat_b = b_idx.unsqueeze(-1).expand_as(sidx)[smask]
        out[flat_b, sidx[smask]] = new[smask]
        out = out - out.mean(dim=1, keepdim=True)
        return out.to(x0.dtype)

    def summary(self) -> Dict[str, float]:
        return {f"{k:g}": float(sum(v) / len(v)) for k, v in sorted(self.stats.items(), reverse=True)}


class EnhancedDiffusion:
    """Zero-terminal-SNR, zero-CoM v-prediction diffusion process with physics losses."""

    def __init__(
        self,
        timesteps: int = 200,
        beta_schedule: str = "cosine",
        device: str | torch.device = "cuda",
        *,
        prediction_type: str = "v",
        zero_terminal_snr: bool = True,
        min_snr_gamma: float = 5.0,
    ) -> None:
        self.timesteps = int(timesteps)
        if self.timesteps < 2:
            raise ValueError(f"timesteps must be >= 2, got {timesteps}.")
        req = torch.device(device)
        self.device = torch.device("cpu") if req.type == "cuda" and not torch.cuda.is_available() else req
        self.prediction_type = str(prediction_type).strip().lower()
        # x0_skip: x0 = sqrt(alpha_bar) * x_t + model_out (EDM-style skip); the model
        # predicts a clean-structure correction, which suits displacement-output EGNN heads.
        if self.prediction_type not in ("v", "x0", "x0_skip", "eps"):
            raise ValueError(
                f"prediction_type must be 'v', 'x0', 'x0_skip', or 'eps'; got {prediction_type!r}."
            )
        if self.prediction_type == "eps" and zero_terminal_snr:
            # x0 = (x_t - sqrt(1 - a) eps) / sqrt(a) divides by ~0 at the last step.
            raise ValueError(
                "prediction_type 'eps' is unstable with zero_terminal_snr: true; "
                "use 'v' (default) or set zero_terminal_snr: false."
            )
        self.min_snr_gamma = float(min_snr_gamma)

        if beta_schedule == "cosine":
            betas = self._cosine_beta_schedule(self.timesteps, s=0.008)
        elif beta_schedule == "linear":
            scale = 1000.0 / float(self.timesteps)
            betas = torch.linspace(
                min(0.999, 1e-4 * scale),
                min(0.999, 0.02 * scale),
                self.timesteps,
                dtype=torch.float64,
            )
        else:
            raise ValueError(f"Unknown beta_schedule: {beta_schedule!r}")

        if zero_terminal_snr:
            betas = self._enforce_zero_terminal_snr(betas)

        self.betas = betas.to(device=self.device, dtype=torch.float32)
        self._precompute_terms()

    @staticmethod
    def _cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
        """Nichol & Dhariwal cosine schedule with full dynamic range (max_beta=0.999)."""
        steps = timesteps + 1
        t = torch.linspace(0, timesteps, steps, dtype=torch.float64)
        f_t = torch.cos(((t / timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = f_t / f_t[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clamp(betas, min=1e-6, max=0.999)

    @staticmethod
    def _enforce_zero_terminal_snr(betas: torch.Tensor) -> torch.Tensor:
        """Rescale betas so sqrt(alpha_bar_T) -> ~0 (Lin et al., WACV 2024)."""
        alphas = 1.0 - betas
        alphas_bar = torch.cumprod(alphas, dim=0)
        sqrt_ab = torch.sqrt(alphas_bar)
        sqrt_ab_0 = sqrt_ab[0].clone()
        sqrt_ab_T = sqrt_ab[-1].clone()
        target_terminal = 1e-4
        sqrt_ab = sqrt_ab - sqrt_ab_T
        denom = (sqrt_ab_0 - sqrt_ab_T).clamp_min(1e-12)
        sqrt_ab = sqrt_ab * ((sqrt_ab_0 - target_terminal) / denom) + target_terminal
        alphas_bar_new = (sqrt_ab ** 2).clamp(min=1e-10, max=1.0 - 1e-7)
        alphas_new = torch.empty_like(alphas_bar_new)
        alphas_new[0] = alphas_bar_new[0]
        alphas_new[1:] = alphas_bar_new[1:] / alphas_bar_new[:-1]
        return (1.0 - alphas_new).clamp(min=1e-6, max=0.999999)

    def _precompute_terms(self) -> None:
        alphas = 1.0 - self.betas
        self.alphas = alphas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat(
            [torch.ones(1, device=self.device, dtype=torch.float32), self.alphas_cumprod[:-1]]
        )
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt((1.0 - self.alphas_cumprod).clamp_min(1e-12))
        self.snr = self.alphas_cumprod / (1.0 - self.alphas_cumprod).clamp_min(1e-12)

        denom = (1.0 - self.alphas_cumprod).clamp_min(1e-12)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / denom
        self.posterior_std = torch.sqrt(self.posterior_variance.clamp_min(1e-20))
        self.posterior_mean_coef1 = self.betas * torch.sqrt(self.alphas_cumprod_prev) / denom
        self.posterior_mean_coef2 = (1.0 - self.alphas_cumprod_prev) * torch.sqrt(alphas) / denom

    def _extract(self, arr: torch.Tensor, t: torch.Tensor, shape: Tuple[int, ...]) -> torch.Tensor:
        out = arr.gather(-1, t.to(arr.device).long())
        return out.reshape(t.shape[0], *((1,) * (len(shape) - 1)))

    def add_noise(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward diffusion in the zero-CoM subspace."""
        x_centered, center = center_coords_v2(x_start)
        if noise is None:
            noise = sample_zero_com_noise(x_centered.shape, device=x_centered.device, dtype=x_centered.dtype)
        else:
            noise, _ = center_coords_v2(noise)

        alpha_t = self._extract(self.sqrt_alphas_cumprod, t, x_centered.shape)
        sigma_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_centered.shape)
        x_noisy = alpha_t * x_centered + sigma_t * noise
        return x_noisy, noise, center

    def compute_v_target(self, x0_centered: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        alpha_t = self._extract(self.sqrt_alphas_cumprod, t, x0_centered.shape)
        sigma_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x0_centered.shape)
        return alpha_t * noise - sigma_t * x0_centered

    def model_output_to_x0_and_eps(
        self,
        model_out: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert model output (``v``, ``x0``, or ``eps``) into zero-CoM ``(x0_pred, eps_pred)``."""
        alpha_t = self._extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sigma_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)

        if self.prediction_type == "v":
            x0_pred = alpha_t * x_t - sigma_t * model_out
            eps_pred = sigma_t * x_t + alpha_t * model_out
        elif self.prediction_type in ("x0", "x0_skip"):
            x0_pred = model_out if self.prediction_type == "x0" else alpha_t * x_t + model_out
            eps_pred = (x_t - alpha_t * x0_pred) / sigma_t.clamp_min(1e-6)
        else:
            eps_pred = model_out
            x0_pred = (x_t - sigma_t * eps_pred) / alpha_t.clamp_min(1e-6)

        x0_pred, _ = center_coords_v2(x0_pred)
        eps_pred, _ = center_coords_v2(eps_pred)
        return x0_pred, eps_pred

    def compute_training_loss(
        self,
        model_out: torch.Tensor,
        x0_centered: torch.Tensor,
        x_noisy: torch.Tensor,
        noise: torch.Tensor,
        t: torch.Tensor,
        *,
        bond_pairs: Optional[torch.Tensor] = None,
        angle_pairs: Optional[torch.Tensor] = None,
        coord_std_nm: float = 1.0,
        bond_loss_weight: float = 2.0,
        local_dist_loss_weight: float = 1.0,
        clash_loss_weight: float = 0.5,
        local_dist_cutoff_nm: float = 0.8,
        clash_cutoff_nm: float = 0.22,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute floored Min-SNR-weighted diffusion loss + SNR-gated molecular geometry losses."""
        snr_t = self.snr.gather(-1, t.long())
        alpha_bar_t = self.alphas_cumprod.gather(-1, t.long())
        gamma = self.min_snr_gamma

        # 1. Core diffusion loss with floored Min-SNR-gamma weighting
        # Floor at 0.15 ensures fine-structure low-noise timesteps (t = 0..4, high SNR)
        # still receive strong gradient signal for covalent bond denoising!
        if self.prediction_type == "v":
            v_target = self.compute_v_target(x0_centered, noise, t)
            per_sample_mse = ((model_out - v_target) ** 2).mean(dim=(1, 2))
            weights = ((torch.clamp(snr_t, max=gamma) + 1.0) / (snr_t + 1.0)).clamp_min(0.15)
            diff_loss = (weights * per_sample_mse).mean()
        elif self.prediction_type in ("x0", "x0_skip"):
            x0_hat = model_out
            if self.prediction_type == "x0_skip":
                x0_hat = self._extract(self.sqrt_alphas_cumprod, t, x_noisy.shape) * x_noisy + model_out
            per_sample_mse = ((x0_hat - x0_centered) ** 2).mean(dim=(1, 2))
            weights = torch.clamp(snr_t, max=gamma) + 1.0
            diff_loss = (weights * per_sample_mse).mean()
        else:
            per_sample_mse = ((model_out - noise) ** 2).mean(dim=(1, 2))
            weights = (torch.clamp(snr_t, max=gamma) / snr_t.clamp_min(1e-6)).clamp_min(0.15)
            diff_loss = (weights * per_sample_mse).mean()

        x0_pred, _ = self.model_output_to_x0_and_eps(model_out, x_noisy, t)
        geom_gate = alpha_bar_t ** 2

        # 2. Covalent bond-length loss (1-2 bonds)
        bond_loss = torch.zeros((), device=x0_centered.device, dtype=torch.float32)
        if bond_loss_weight > 0.0 and bond_pairs is not None and bond_pairs.numel() > 0:
            i_b, j_b = bond_pairs[0], bond_pairs[1]
            pred_d = torch.linalg.norm(x0_pred[:, i_b] - x0_pred[:, j_b] + 1e-8, dim=-1)
            true_d = torch.linalg.norm(x0_centered[:, i_b] - x0_centered[:, j_b] + 1e-8, dim=-1)
            per_sample_bond = F.smooth_l1_loss(pred_d, true_d, beta=0.01, reduction="none").mean(dim=1)
            bond_loss = (geom_gate * per_sample_bond).mean()

        # 3. 1-3 angle pairs + local pairwise distances + steric clash hinge
        local_loss = torch.zeros((), device=x0_centered.device, dtype=torch.float32)
        clash_loss = torch.zeros((), device=x0_centered.device, dtype=torch.float32)

        if local_dist_loss_weight > 0.0 and angle_pairs is not None and angle_pairs.numel() > 0:
            i_a, j_a = angle_pairs[0], angle_pairs[1]
            pred_da = torch.linalg.norm(x0_pred[:, i_a] - x0_pred[:, j_a] + 1e-8, dim=-1)
            true_da = torch.linalg.norm(x0_centered[:, i_a] - x0_centered[:, j_a] + 1e-8, dim=-1)
            per_sample_angle = F.smooth_l1_loss(pred_da, true_da, beta=0.015, reduction="none").mean(dim=1)
            local_loss = local_loss + (geom_gate * per_sample_angle).mean()

        n_atoms = x0_centered.shape[1]
        if (local_dist_loss_weight > 0.0 or clash_loss_weight > 0.0) and n_atoms > 2:
            if n_atoms <= 1024:
                x0_sub = x0_centered
                xp_sub = x0_pred
            else:
                sub_idx = torch.randperm(n_atoms, device=x0_centered.device)[:512]
                x0_sub = x0_centered[:, sub_idx]
                xp_sub = x0_pred[:, sub_idx]

            d_true = torch.cdist(x0_sub.float(), x0_sub.float())
            d_pred = torch.cdist(xp_sub.float(), xp_sub.float())
            eye_mask = ~torch.eye(d_true.shape[1], device=d_true.device, dtype=torch.bool).unsqueeze(0)

            scale_norm = max(float(coord_std_nm), 1e-6)
            if local_dist_loss_weight > 0.0:
                cutoff_norm = local_dist_cutoff_nm / scale_norm
                local_mask = eye_mask & (d_true < cutoff_norm)
                denom = local_mask.float().sum(dim=(1, 2)).clamp_min(1.0)
                pair_err = F.smooth_l1_loss(d_pred, d_true, beta=0.02, reduction="none") * local_mask.float()
                per_sample_local = pair_err.sum(dim=(1, 2)) / denom
                local_loss = local_loss + (geom_gate * per_sample_local).mean()

            if clash_loss_weight > 0.0:
                clash_norm = clash_cutoff_nm / scale_norm
                nonbonded_mask = eye_mask & (d_true > clash_norm)
                min_allowed = torch.minimum(torch.full_like(d_true, clash_norm), 0.95 * d_true)
                violation = F.relu(min_allowed - d_pred) * nonbonded_mask.float()
                per_sample_clash = (violation ** 2).sum(dim=(1, 2)) / float(d_true.shape[1])
                clash_loss = (geom_gate * per_sample_clash).mean() * 10.0

        total = (
            diff_loss
            + bond_loss_weight * bond_loss
            + local_dist_loss_weight * local_loss
            + clash_loss_weight * clash_loss
        )
        metrics = {
            "total": float(total.detach().item()),
            "diff": float(diff_loss.detach().item()),
            "bond": float(bond_loss.detach().item()),
            "local_dist": float(local_loss.detach().item()),
            "clash": float(clash_loss.detach().item()),
        }
        return total, metrics

    def _effective_noise_scale(
        self,
        t_val: int,
        noise_scale: float,
        *,
        noise_schedule_mode: str = "annealed",
        refine_fraction: float = 0.25,
        refine_noise_scale: float = 0.0,
    ) -> float:
        """Compute per-step exploration scale (cosine-annealed to refine_noise_scale near t=0)."""
        if noise_scale <= 0.0:
            return 0.0
        mode = str(noise_schedule_mode).strip().lower()
        if mode == "constant":
            return float(noise_scale)

        frac = float(t_val) / max(1.0, float(self.timesteps - 1))
        rf = float(max(0.0, min(0.5, refine_fraction)))
        if rf <= 0.0 or frac >= rf:
            return float(noise_scale)

        u = frac / rf
        w = 0.5 * (1.0 - math.cos(math.pi * u))
        return float(refine_noise_scale) + (float(noise_scale) - float(refine_noise_scale)) * w

    @torch.inference_mode()
    def sample_batch(
        self,
        model: torch.nn.Module,
        batch_size: int,
        num_atoms: int,
        *,
        sampler: str = "ddim",
        sampling_steps: Optional[int] = 50,
        ddim_eta: float = 1.0,
        noise_scale: float = 1.0,
        noise_schedule_mode: str = "annealed",
        refine_fraction: float = 0.25,
        refine_noise_scale: float = 0.0,
        collective_smoother: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
        collective_explore_gain: float = 2.0,
        use_bf16: bool = True,
        x0_guidance: Optional["ChiralityGuidance"] = None,
    ) -> torch.Tensor:
        """Generate a batch of zero-CoM normalized conformations ``[B, N, 3]``.

        When ``noise_scale > 1.0`` and ``noise_schedule_mode == 'annealed'``,
        excess conformational exploration ``(noise_scale - 1.0)`` is injected
        during the global-fold window ``[refine_fraction, 0.92]`` via
        **spherical variance-preserving collective perturbations** along the
        polymer/residue chain (moving segments coherently across barriers while
        keeping unit marginal variance so the per-step noise stays bounded).
        The final ``refine_fraction`` steps run clean
        deterministic denoising ending in a direct Tweedie ``x0`` readout.
        """
        sampler_norm = str(sampler).strip().lower()
        steps = self.timesteps if sampling_steps is None else min(int(sampling_steps), self.timesteps)
        if steps < 2:
            steps = 2

        if steps == self.timesteps:
            schedule = list(range(self.timesteps - 1, -1, -1))
        else:
            raw = torch.linspace(self.timesteps - 1, 0, steps).round().long().tolist()
            schedule = []
            for s in raw:
                if not schedule or s < schedule[-1]:
                    schedule.append(int(s))
            if schedule[-1] != 0:
                schedule.append(0)

        x_t = sample_zero_com_noise((batch_size, num_atoms, 3), device=self.device, dtype=torch.float32)

        amp_enabled = use_bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if amp_enabled else torch.float32
        annealed_mode = str(noise_schedule_mode).strip().lower() != "constant"
        rf = float(max(0.0, min(0.5, refine_fraction)))
        explore_hi = 0.92

        for idx, t_val in enumerate(schedule):
            t_prev = schedule[idx + 1] if idx + 1 < len(schedule) else -1
            eff_scale = self._effective_noise_scale(
                t_val,
                noise_scale,
                noise_schedule_mode=noise_schedule_mode,
                refine_fraction=rf,
                refine_noise_scale=refine_noise_scale,
            )

            t_tensor = torch.full((batch_size,), t_val, device=self.device, dtype=torch.long)
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                model_out = model(x_t, t_tensor)
            model_out = model_out.float()
            x0_pred, eps_pred = self.model_output_to_x0_and_eps(model_out, x_t, t_tensor)
            frac = float(t_val) / max(1.0, float(self.timesteps - 1))

            # Direct Tweedie final readout at the last denoising step (t_prev <= 0)
            # avoids injecting residual eps noise into t=0.
            if t_prev <= 0:
                if x0_guidance is not None and x0_guidance.active(frac, final=True):
                    x0_pred = x0_guidance(x0_pred, frac)
                x_t = x0_pred
                break

            if x0_guidance is not None and x0_guidance.active(frac, final=False):
                # x0 projection guidance; keep eps consistent with (x_t, guided x0).
                ab_now = self.alphas_cumprod[t_val]
                x0_pred = x0_guidance(x0_pred, frac)
                eps_pred = (x_t - torch.sqrt(ab_now) * x0_pred) / torch.sqrt((1.0 - ab_now).clamp_min(1e-12))
            # In annealed mode, keep local step stochasticity <= 1.0 (and strictly
            # annealed to refine_noise_scale inside the refinement tail); excess
            # exploration (noise_scale > 1.0) is applied via spherical collective
            # mixing below!
            if annealed_mode:
                step_noise_scale = (
                    float(refine_noise_scale)
                    if frac < rf
                    else min(1.0, eff_scale)
                )
            else:
                step_noise_scale = eff_scale

            ab_t = self.alphas_cumprod[t_val]
            ab_prev = self.alphas_cumprod[t_prev]
            base_sigma = torch.sqrt(
                ((1.0 - ab_prev) / (1.0 - ab_t).clamp_min(1e-12))
                * (1.0 - ab_t / ab_prev.clamp_min(1e-12)).clamp_min(0.0)
            )

            if sampler_norm == "ddpm" and t_prev == t_val - 1:
                c1 = self.posterior_mean_coef1[t_val]
                c2 = self.posterior_mean_coef2[t_val]
                std = self.posterior_std[t_val]
                mean = c1 * x0_pred + c2 * x_t
                if step_noise_scale > 0.0:
                    z = sample_zero_com_noise(x_t.shape, device=self.device, dtype=torch.float32)
                    x_t = mean + std * step_noise_scale * z
                else:
                    x_t = mean
            elif sampler_norm == "heun" and step_noise_scale == 0.0:
                x_euler = torch.sqrt(ab_prev) * x0_pred + torch.sqrt((1.0 - ab_prev).clamp_min(1e-12)) * eps_pred
                t_prev_tensor = torch.full((batch_size,), t_prev, device=self.device, dtype=torch.long)
                with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                    out_next = model(x_euler, t_prev_tensor)
                x0_next, eps_next = self.model_output_to_x0_and_eps(out_next.float(), x_euler, t_prev_tensor)
                x0_avg = 0.5 * (x0_pred + x0_next)
                eps_avg = 0.5 * (eps_pred + eps_next)
                x_t = torch.sqrt(ab_prev) * x0_avg + torch.sqrt((1.0 - ab_prev).clamp_min(1e-12)) * eps_avg
            else:
                eff_eta = float(ddim_eta) * step_noise_scale
                sigma = min(1.0, eff_eta) * base_sigma if annealed_mode else eff_eta * base_sigma
                dir_coeff = torch.sqrt((1.0 - ab_prev - sigma ** 2).clamp_min(0.0))
                x_mean = torch.sqrt(ab_prev) * x0_pred + dir_coeff * eps_pred
                if sigma > 0.0:
                    z = sample_zero_com_noise(x_t.shape, device=self.device, dtype=torch.float32)
                    x_t = x_mean + sigma * z
                else:
                    x_t = x_mean

            # Spherical variance-preserving collective exploration when noise_scale > 1.0
            if annealed_mode and eff_scale > 1.0 and rf <= frac <= explore_hi and collective_explore_gain > 0.0:
                u_band = (frac - rf) / max(1e-6, explore_hi - rf)
                bump = math.sin(math.pi * u_band)
                theta = min(
                    1.05,
                    float(collective_explore_gain) * bump * math.log1p(eff_scale - 1.0) * float(base_sigma.item()),
                )
                if theta > 1e-6:
                    if collective_smoother is not None:
                        z_exp = sample_collective_zero_com_noise(
                            x_t.shape, collective_smoother, corr_fraction=0.80, device=self.device
                        )
                    else:
                        z_exp = sample_zero_com_noise(x_t.shape, device=self.device, dtype=torch.float32)
                    x_t = math.cos(theta) * x_t + math.sin(theta) * z_exp

            x_t, _ = center_coords_v2(x_t)

        return x_t
