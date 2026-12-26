#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse, contextlib, glob, io, os, re
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
from scipy.linalg import eig
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy import ndimage
from scipy.interpolate import interpn
import matplotlib.pyplot as plt
from tqdm import tqdm

from common.feature_contract import feature_schema, resolve_vcn_features, zmatrix_banner
from common.config import check_diffusion_topology_path, normalize_config_aliases
from tools.frame_weights import segment_weights_to_frame_weights
from tools.tensor_table import save_tensor_table
from utils.mdtraj_io import iterload as quiet_md_iterload
from utils.mdtraj_io import load as quiet_md_load
from utils.mdtraj_io import load_frame as quiet_md_load_frame
from utils.mdtraj_io import load_topology as quiet_md_load_topology
from utils.mdtraj_io import filter_dcdplugin_messages
from utils.mdtraj_io import save_psf

try:
    import yaml
except ImportError as e:
    raise SystemExit("Need pyyaml. Install: pip install pyyaml") from e

try:
    import mdtraj as md
except ImportError as e:
    raise SystemExit("Need mdtraj. Install: pip install mdtraj") from e

from vcn.zmatrix import get_minimal_internal_coordinates, sincos_column_pairs, zmatrix_scheme_name

KB_KCAL_PER_MOL_K = 0.00198720425864083


# =========================================================
# === File finding & pairing (recursive + (subdir, tag)) ===
# =========================================================

def find_matching(root: str, pattern: str) -> List[str]:
    return sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))

def pair_by_subdir_tag(files: List[str], root: str, tag_re: str) -> Dict[Tuple[str, str], str]:
    m: Dict[Tuple[str, str], str] = {}
    cre = re.compile(tag_re)
    for fp in files:
        rel = os.path.relpath(fp, root)
        sub = os.path.dirname(rel)
        bname = os.path.basename(fp)
        mm = cre.search(bname)
        if mm:
            tag = mm.group(1)
            key = (sub, tag)
            if key in m:
                raise ValueError(
                    f"Multiple files map to the same RiteWeight pair key {key}: "
                    f"{m[key]} and {fp}. Tighten the file patterns."
                )
            m[key] = fp
    return m

def find_pairs_dcd_colvars(
    roots: List[str],
    dcd_pattern: str,
    colvars_pattern: str,
    tag_re: str = r"([ABM])",
) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for root in roots:
        dcds = find_matching(root, dcd_pattern)
        cols = find_matching(root, colvars_pattern)

        if not dcds:
            print(f"[WARN] No DCD files under {root} matching {dcd_pattern!r}")
            continue
        if not cols:
            print(f"[WARN] No colvars files under {root} matching {colvars_pattern!r}")
            continue

        m_d = pair_by_subdir_tag(dcds, root, tag_re)
        m_c = pair_by_subdir_tag(cols, root, tag_re)
        common = sorted(set(m_d) & set(m_c))
        local_pairs = [(m_d[k], m_c[k]) for k in common]
        if not local_pairs:
            print(f"[WARN] No matching (dcd,colvars) pairs found in root={root} with tag_re={tag_re}")
        pairs.extend(local_pairs)

    if not pairs:
        raise FileNotFoundError("No matching (dcd, colvars) pairs found across all folders.")
    return sorted(pairs)


# =========================================================
# === Colvars reader & alignment ===
# =========================================================

def read_colvars_traj(path: str) -> pd.DataFrame:
    colnames = None
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                tokens = s.lstrip("#").strip().split()
                if len(tokens) >= 2 and all("=" not in t for t in tokens):
                    colnames = tokens
            else:
                break

    df = pd.read_csv(path, sep=r'\s+', comment="#", header=None)
    if colnames is not None and len(colnames) == df.shape[1]:
        df.columns = colnames
    else:
        df.columns = [f"col{i}" for i in range(df.shape[1])]
    return df

def maybe_align_colvars(df: pd.DataFrame, n_frames: int, allow_skip_first: bool) -> Tuple[pd.DataFrame, str]:
    if len(df) == n_frames:
        return df, "ok"
    if allow_skip_first and len(df) == n_frames + 1:
        return df.iloc[1:].reset_index(drop=True), "skip_first_colvars"
    return df, "mismatch"

def dedup_columns_keep_first(cols: List[str]) -> List[str]:
    seen = set()
    out = []
    for c in cols:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out

def determine_AB_functor(basin_A, basin_B, basin_size, basin_size_B=None):
    """Box basins: |x - center| <= half-width per CV. basin_size_B defaults to basin_size."""
    basin_A = np.asarray(basin_A, float)
    basin_B = np.asarray(basin_B, float)

    def half_widths(size):
        return np.full_like(basin_A, float(size)) if np.isscalar(size) else np.asarray(size, float)

    size_A = half_widths(basin_size)
    size_B = half_widths(basin_size if basin_size_B is None else basin_size_B)

    def in_basin(x, center, size):
        return np.all(np.abs(np.asarray(x, float) - center) <= size)

    def determine_AB(x):
        if in_basin(x, basin_A, size_A):
            return "A"
        if in_basin(x, basin_B, size_B):
            return "B"
        return "M"

    return determine_AB


# =========================================================
# === Features: distances / internal_zmat (atom_order or atomselect) ===
# =========================================================

def features_distances(traj: "md.Trajectory", atom_pairs: List[List[int]]) -> np.ndarray:
    pairs = np.array(atom_pairs, dtype=int)
    return md.compute_distances(traj, pairs)  # nm

def resolve_zmat_atoms(
    top: "md.Topology",
    internal_cfg: Dict[str, Any],
) -> List[int]:
    """
    Resolve Z-matrix atom indices from either:
      - internal_cfg["atom_order"] : explicit list
      - internal_cfg["atomselect"] : mdtraj selection DSL
    For reproducibility, default ordering is sorted indices ("index").
    """
    if "atom_order" in internal_cfg and internal_cfg["atom_order"] is not None:
        ao = [int(x) for x in internal_cfg["atom_order"]]
        if len(ao) < 4:
            raise ValueError("internal_zmat.atom_order must have at least 4 atoms.")
        return ao

    sel = internal_cfg.get("atomselect", None)
    if not sel:
        raise ValueError("internal_zmat must define either atom_order or atomselect.")

    idx = top.select(sel)
    if idx.size < 4:
        raise ValueError(f"atomselect picked {idx.size} atoms (<4). Selection: {sel}")

    # limit number of atoms if requested
    max_atoms = internal_cfg.get("max_atoms", None)
    if max_atoms is not None:
        max_atoms = int(max_atoms)
        idx = idx[:max_atoms]
        if idx.size < 4:
            raise ValueError("max_atoms made selected atoms <4; need at least 4.")

    order = internal_cfg.get("order", "index")
    if order == "index":
        ao = sorted(map(int, idx.tolist()))
    else:
        raise ValueError(f"Unsupported internal_zmat.order: {order}")

    return ao

def features_internal_zmat(traj: "md.Trajectory", atom_order: List[int], scheme: Optional[str] = None) -> np.ndarray:
    """
    Return the exact internal-coordinate representation used by VCN.

    ``get_minimal_internal_coordinates`` accepts one-based atom indices;
    RiteWeight resolves zero-based MDTraj indices, so convert only the index
    convention here and keep all feature computation in the shared function.
    """
    ao = list(map(int, atom_order))
    if len(ao) < 4:
        raise ValueError("internal_zmat needs N>=4 atoms.")
    _, values = get_minimal_internal_coordinates(traj, [index + 1 for index in ao], scheme=scheme)
    return values


def features_colvars(df: pd.DataFrame, colvars_cfg: Dict[str, Any]) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Use a few colvars columns as features; periodic columns become (sin, cos) pairs."""
    columns = list(colvars_cfg["columns"])
    periodic = set(colvars_cfg.get("periodic") or [])
    unknown = periodic - set(columns)
    if unknown:
        raise ValueError(f"features.colvars.periodic lists unused columns: {sorted(unknown)}")
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise SystemExit(f"features.colvars.columns missing in colvars file: {missing}")
    scale = 1.0 if str(colvars_cfg.get("angle_unit", "degree")).lower() == "radian" else np.pi / 180.0
    blocks, pairs, width = [], [], 0
    for column in columns:
        values = df[column].to_numpy(dtype=np.float64)
        if column in periodic:
            blocks += [np.sin(values * scale), np.cos(values * scale)]
            pairs.append((width, width + 1))
            width += 2
        else:
            blocks.append(values)
            width += 1
    return np.column_stack(blocks), pairs


def standardize_for_clustering(X: np.ndarray, sincos_pairs: List[Tuple[int, int]], eps: float = 1e-12) -> np.ndarray:
    """Scale features so every coordinate contributes comparably to Euclidean cluster distances.

    Plain columns are z-scored. Each (sin, cos) pair of a dihedral is centred and divided
    by one common factor sqrt(var sin + var cos), so the circle stays a circle and the
    distance stays continuous across +-pi. Only used for the RiteWeight partition; the
    cached features and the VCN inputs keep their physical values.
    """
    Z = np.asarray(X, dtype=np.float64)
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    for i, j in sincos_pairs:
        common = np.sqrt(sd[i] ** 2 + sd[j] ** 2)
        sd[i] = sd[j] = common
    sd = np.where(sd > eps, sd, 1.0)
    return (Z - mu) / sd


# =========================================================
# === RiteWeight core ===
# =========================================================

def assign_clusters_random_centers(X: np.ndarray, n_clusters: int, rng: np.random.Generator) -> np.ndarray:
    """Voronoi labels for n_clusters random frames as centres (exact nearest centre, Euclidean).

    KD-tree query on all cores: same labels as the dense distance matrix, but ~10-500x faster
    because MD frames lie on a low-dimensional manifold even when the feature vector is long.
    """
    M = X.shape[0]
    if n_clusters >= M:
        raise ValueError(f"n_clusters ({n_clusters}) must be < #configs ({M}).")
    center_idx = rng.choice(M, size=n_clusters, replace=False)
    _, labels = cKDTree(X[center_idx]).query(X, k=1, workers=-1)
    return labels.astype(np.int32, copy=False)

def build_transition_matrix(start_labels, end_labels, w, n_clusters, eps=1e-15):
    T_num = np.zeros((n_clusters, n_clusters), dtype=np.float64)
    wI = np.zeros(n_clusters, dtype=np.float64)
    wI[:] = np.bincount(start_labels, weights=w, minlength=n_clusters)
    T_num[:] = np.bincount(np.asarray(start_labels, np.int64) * n_clusters + end_labels,
                           weights=w, minlength=n_clusters * n_clusters).reshape(n_clusters, n_clusters)
    T = T_num / (wI[:, None] + eps)
    zero = wI <= eps
    if np.any(zero):
        T[zero, :] = 0.0
        T[zero, np.where(zero)[0]] = 1.0
    T = np.clip(T, 0.0, 1.0)
    rs = T.sum(axis=1, keepdims=True)
    T = T / (rs + eps)
    return T, wI

def _perron_left_eigenvector(T_sub: np.ndarray) -> np.ndarray:
    """Left eigenvector for eigenvalue 1 of an irreducible row-stochastic matrix.

    Solves pi (T - I) = 0 with sum(pi) = 1 directly (O(n^3) LU, much cheaper than a full eig);
    falls back to eig if the solve is singular or gives a clearly negative/non-finite vector.
    """
    n = T_sub.shape[0]
    if n == 1:
        return np.ones(1)
    A = T_sub.T - np.eye(n)
    A[-1, :] = 1.0
    b = np.zeros(n); b[-1] = 1.0
    try:
        v = np.linalg.solve(A, b)
        if np.all(np.isfinite(v)) and v.min() >= -1e-10 * max(v.max(), 1e-300):
            v = np.clip(v, 0.0, None); s = float(v.sum())
            if s > 0.0:
                return v / s
    except np.linalg.LinAlgError:
        pass
    vals, vecs = eig(T_sub.T)
    idx = int(np.argmin(np.abs(vals - 1.0)))
    v = np.abs(np.real(vecs[:, idx]))
    s = float(v.sum())
    if not np.isfinite(s) or s <= 0.0:
        raise RuntimeError("Invalid stationary distribution.")
    return v / s


def stationary_distribution(T: np.ndarray, wI: Optional[np.ndarray] = None, eps: float = 1e-12) -> np.ndarray:
    """Long-time distribution reached from the current cluster weights ``wI``.

    In the ergodic case (one strongly connected component spanning all clusters)
    this is the Perron-Frobenius left eigenvector of T. Otherwise, only clusters
    that contain segment starts (wI > eps) are used, so empty clusters cannot act
    as absorbing states. Transient clusters, which trajectories leave without
    returning, get zero weight; their mass flows to the closed classes with the
    absorption probabilities of the chain. Each closed class keeps its own mass plus
    the mass it absorbs, spread by its own stationary vector. With a single closed
    class this equals the unique stationary distribution of the active chain.
    """
    n = T.shape[0]
    if wI is not None:
        active = np.where(wI > eps)[0]
        if active.size == 0:
            active = np.arange(n)
    else:
        active = np.arange(n)
    mass0 = (np.asarray(wI, dtype=np.float64)[active] if wI is not None
             else np.ones(active.size, dtype=np.float64))

    Ta = np.array(T[np.ix_(active, active)], dtype=np.float64)
    n_comp, comp_lbl = connected_components(Ta > 1e-15, directed=True, connection="strong")
    if n_comp == 1 and active.size == n:
        return _perron_left_eigenvector(T)

    # Transitions into clusters without segment starts leave the active chain;
    # renormalize, and let a cluster with no remaining exit keep its mass.
    rs = Ta.sum(axis=1)
    dead = rs <= 1e-15
    Ta[~dead] /= rs[~dead, None]
    Ta[dead, :] = 0.0
    Ta[dead, dead] = 1.0

    # A component is closed when no transition leaves it.
    leaves = np.zeros(n_comp, dtype=bool)
    rows, cols = np.nonzero(Ta > 1e-15)
    cross = comp_lbl[rows] != comp_lbl[cols]
    leaves[comp_lbl[rows[cross]]] = True
    closed_state = ~leaves[comp_lbl]

    absorbed = mass0 * closed_state
    transient = np.where(~closed_state)[0]
    if transient.size:
        closed = np.where(closed_state)[0]
        Q = Ta[np.ix_(transient, transient)]
        R = Ta[np.ix_(transient, closed)]
        # Mass first entering each closed cluster: m_T (I - Q)^-1 R.
        entry = np.linalg.solve((np.eye(transient.size) - Q).T, mass0[transient])
        absorbed[closed] += entry @ R

    pi_active = np.zeros(active.size, dtype=np.float64)
    for c in np.unique(comp_lbl[closed_state]):
        nodes = np.where(comp_lbl == c)[0]
        mass = float(absorbed[nodes].sum())
        if mass <= 0.0:
            continue
        if nodes.size == 1:
            pi_active[nodes[0]] = mass
            continue
        pi_active[nodes] = _perron_left_eigenvector(Ta[np.ix_(nodes, nodes)]) * mass

    pi = np.zeros(n, dtype=np.float64)
    pi[active] = pi_active
    s = float(pi.sum())
    if not np.isfinite(s) or s <= 0.0:
        if wI is not None and float(np.sum(wI)) > 0.0:
            return np.asarray(wI, dtype=np.float64) / float(np.sum(wI))
        raise RuntimeError("Invalid stationary distribution.")
    return pi / s

@dataclass
class RiteWeightResult:
    w_segment: np.ndarray
    w_frame_nonzero: np.ndarray
    frame_map: np.ndarray
    w_frame_transition: np.ndarray
    w_frame_fel: np.ndarray
    delta_history: List[float]


def riteweight(X, seg_start_idx, seg_end_idx, n_clusters, n_iter, tol, tol_window, avg_last, seed):
    rng = np.random.default_rng(seed)
    Nseg = seg_start_idx.size
    w = np.full(Nseg, 1.0 / Nseg, dtype=np.float64)
    w_prev = w.copy()
    delta_hist: List[float] = []
    ok = 0
    accum: List[np.ndarray] = []

    for it in tqdm(range(1, n_iter + 1)):
        labels = assign_clusters_random_centers(X, n_clusters, rng)
        start_lab = labels[seg_start_idx]
        end_lab = labels[seg_end_idx]

        T, wI = build_transition_matrix(start_lab, end_lab, w, n_clusters)
        pi = stationary_distribution(T, wI=wI)

        scale = pi / (wI + 1e-15)
        w_new = w * scale[start_lab]
        w_new = np.clip(w_new, 0.0, np.inf)
        w_sum = float(w_new.sum())
        if not np.isfinite(w_sum) or w_sum <= 0.0:
            w_new = w.copy()
        else:
            w_new /= w_sum

        delta = float(np.sum(np.abs(w_new - w_prev)))
        delta_hist.append(delta)
        ok = ok + 1 if delta < tol else 0

        if it > max(1, n_iter - avg_last):
            accum.append(w_new.copy())

        w_prev = w
        w = w_new
        if ok >= tol_window:
            break

    if accum:
        w_final = np.mean(np.stack(accum, axis=0), axis=0)
        w_final = np.clip(w_final, 0.0, np.inf)
        w_final /= w_final.sum()
    else:
        w_final = w

    w_frame_transition, w_frame_fel = segment_weights_to_frame_weights(
        X.shape[0], seg_start_idx, seg_end_idx, w_final
    )
    mask = w_frame_transition > 0
    frame_map = np.where(mask)[0]
    w_frame_nonzero = w_frame_transition[mask]
    w_frame_nonzero /= w_frame_nonzero.sum()

    return RiteWeightResult(
        w_segment=w_final,
        w_frame_nonzero=w_frame_nonzero,
        frame_map=frame_map,
        w_frame_transition=w_frame_transition,
        w_frame_fel=w_frame_fel,
        delta_history=delta_hist,
    )


# =========================================================
# === FEL / PMF utilities (Gaussian smoothing + GROMACS-like .dat) ===
# =========================================================

def fes_from_prob(P, T_K, floor=1e-300):
    kT = KB_KCAL_PER_MOL_K * T_K
    P2 = np.clip(P, floor, 1.0)
    F = -kT * np.log(P2)
    F -= np.nanmin(F[np.isfinite(F)])
    return F

def gaussian_smooth_F(F: np.ndarray, sigma_bins: Optional[List[float]], F_max: Optional[float] = None) -> np.ndarray:
    if sigma_bins is None:
        return F
    sig = np.asarray(sigma_bins, float)
    if np.all(sig <= 0):
        return F
    G = ndimage.gaussian_filter(F, sigma=sig, mode="nearest")
    G -= np.nanmin(G[np.isfinite(G)])
    if F_max is not None:
        G = np.minimum(G, float(F_max))
    return G

def save_gromacs_like(filename: str, F: np.ndarray, edges: List[np.ndarray], cvs: List[str],
                     periodicities: List[int], xlim=None, ylim=None):
    ndim = F.ndim
    ctrs = [0.5 * (e[:-1] + e[1:]) for e in edges]
    nbin = [len(e) - 1 for e in edges]

    # apply xlim/ylim by re-gridding (same bins, new extents)
    xlim = xlim or [edges[0][0], edges[0][-1]]
    new_edges = [np.linspace(float(xlim[0]), float(xlim[1]), nbin[0] + 1)]
    if ndim == 2:
        ylim = ylim or [edges[1][0], edges[1][-1]]
        new_edges.append(np.linspace(float(ylim[0]), float(ylim[1]), nbin[1] + 1))
    new_ctrs = [0.5 * (e[:-1] + e[1:]) for e in new_edges]

    if len(periodicities) != ndim:
        raise ValueError(f"periodicities length {len(periodicities)} != ndim {ndim}")

    with open(filename, "w") as f:
        f.write(f"# {ndim}\n")
        for d in range(ndim):
            rmin = new_edges[d][0]
            binw = new_edges[d][1] - new_edges[d][0]
            f.write(f"# {rmin: .14e} {binw: .14e} {nbin[d]:8d} {int(periodicities[d])}\n")

        if ndim == 1:
            for i, x in enumerate(new_ctrs[0]):
                f.write(f"{x: .14e} {F[i]: .14e}\n")
        else:
            for i, x in enumerate(new_ctrs[0]):
                for j, y in enumerate(new_ctrs[1]):
                    f.write(f"{x: .14e} {y: .14e} {F[i, j]: .14e}\n")
                f.write("\n")

    # a quick pdf (like your reference code)
    pdf = filename + ".png"
    if ndim == 1:
        plt.figure()
        plt.plot(new_ctrs[0], F)
        plt.xlabel(cvs[0]); plt.ylabel("Free Energy (kcal/mol)")
        plt.tight_layout(); plt.savefig(pdf); plt.close()
    else:
        plt.figure()
        Xp, Yp = np.meshgrid(new_ctrs[0], new_ctrs[1], indexing="ij")
        plt.contourf(Xp, Yp, F, levels=20, cmap="RdBu_r")
        plt.colorbar(label="Free Energy (kcal/mol)")
        plt.xlabel(cvs[0]); plt.ylabel(cvs[1])
        plt.tight_layout(); plt.savefig(pdf); plt.close()

def weighted_hist_1d(x, w, bins, xlim=None):
    if xlim is None:
        xlim = (float(np.min(x)), float(np.max(x)))
    hist, edges = np.histogram(x, bins=bins, range=xlim, weights=w)
    P = hist.astype(np.float64)
    P /= P.sum() if P.sum() > 0 else 1.0
    centers = 0.5 * (edges[:-1] + edges[1:])
    return P, centers, edges

def weighted_hist_2d(x, y, w, bins, xlim=None, ylim=None):
    if xlim is None:
        xlim = (float(np.min(x)), float(np.max(x)))
    if ylim is None:
        ylim = (float(np.min(y)), float(np.max(y)))
    H, xedges, yedges = np.histogram2d(x, y, bins=bins, range=[xlim, ylim], weights=w)
    P = H.astype(np.float64)
    P /= P.sum() if P.sum() > 0 else 1.0
    xcent = 0.5 * (xedges[:-1] + xedges[1:])
    ycent = 0.5 * (yedges[:-1] + yedges[1:])
    return P, xcent, ycent, xedges, yedges

def save_scaled_pmf_if_requested(
    *,
    F: np.ndarray,
    edges: List[np.ndarray],
    cvs: List[str],
    periodicities: List[int],
    xlim,
    ylim,
    out_dir: str,
    scaled_bins: Optional[int],
    scaled_filename: str,
):
    """
    Resample F onto a coarser grid (scaled_bins per dimension) via linear interpolation,
    then save in gromacs-like .dat (+ .pdf).
    """
    if scaled_bins is None:
        return
    scaled_bins = int(scaled_bins)
    if scaled_bins <= 1:
        print("[WARN] scaled_bins <= 1, skip scaled output.")
        return

    ndim = F.ndim
    print(f"Generating scaled-down free energy ({scaled_bins} bins/dim)...")

    # original centers
    ctrs = [0.5 * (e[:-1] + e[1:]) for e in edges]

    # scaled edges/centers
    scaled_edges = [np.linspace(float(e[0]), float(e[-1]), scaled_bins + 1) for e in edges]
    scaled_ctrs = [0.5 * (e[:-1] + e[1:]) for e in scaled_edges]

    # interpolate
    if ndim == 1:
        xi = scaled_ctrs[0][:, None]
        F_scaled = interpn(
            ctrs, F, xi,
            method="linear",
            bounds_error=False,
            fill_value=np.nan
        ).reshape(scaled_bins)
    elif ndim == 2:
        Xn, Yn = np.meshgrid(scaled_ctrs[0], scaled_ctrs[1], indexing="ij")
        xi = np.stack([Xn, Yn], axis=-1).reshape(-1, 2)
        F_scaled = interpn(
            ctrs, F, xi,
            method="linear",
            bounds_error=False,
            fill_value=np.nan
        ).reshape(scaled_bins, scaled_bins)
    else:
        raise ValueError("Only 1D/2D PMF supported for scaled output.")

    # shift min to 0 (ignore nan)
    F_scaled -= np.nanmin(F_scaled)

    scaled_out_path = os.path.join(out_dir, scaled_filename)
    save_gromacs_like(scaled_out_path, F_scaled, scaled_edges, cvs, periodicities, xlim, ylim)
    print(f"Saved scaled free energy to {scaled_out_path} (+ .pdf)")

# =========================================================
# === Feature caching (with metadata validation) ===
# =========================================================


def cache_meta_dict(mode: str, cfg_features: dict, top_path: str, stride: int,
                    lag: int, pairs: List[Tuple[str, str]]) -> dict:
    """Minimal metadata to validate cache reproducibility."""
    meta = {
        "mode": mode,
        "feature_schema": feature_schema(cfg_features.get("internal_zmat", {}).get("scheme")),
        "top": os.path.abspath(top_path),
        "top_size": os.path.getsize(top_path),
        "top_mtime_ns": os.stat(top_path).st_mtime_ns,
        "stride": int(stride),
        "lag": int(lag),
        "sources": [
            {
                "dcd": os.path.abspath(dcd),
                "dcd_size": os.path.getsize(dcd),
                "dcd_mtime_ns": os.stat(dcd).st_mtime_ns,
                "colvars": os.path.abspath(colvars),
                "colvars_size": os.path.getsize(colvars),
                "colvars_mtime_ns": os.stat(colvars).st_mtime_ns,
            }
            for dcd, colvars in pairs
        ],
    }
    if mode == "internal_zmat":
        meta["internal_zmat"] = cfg_features.get("internal_zmat", {})
    elif mode == "distances":
        meta["distances"] = cfg_features.get("distances", {})
    return meta

def meta_to_string(meta: dict) -> str:
    # stable-ish string; YAML dump is convenient but keep dependency-free
    import json
    return json.dumps(meta, sort_keys=True)

def save_features_csv(path: str, X: np.ndarray, meta: dict):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    header = "META=" + meta_to_string(meta)
    np.savetxt(path, X, delimiter=",", header=header, comments="")
    print(f"[INFO] Saved features CSV: {path}  shape={X.shape}")

def load_features_csv(path: str) -> Tuple[np.ndarray, Optional[dict]]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        first = f.readline().strip()
    meta = None
    if first.startswith("META="):
        import json
        meta = json.loads(first[len("META="):])
        # load remainder as numeric
        X = np.loadtxt(path, delimiter=",", comments="#", skiprows=1)
    else:
        X = np.loadtxt(path, delimiter=",", comments="#")
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    print(f"[INFO] Loaded features CSV: {path}  shape={X.shape}")
    return X, meta

def save_features_npz(path: str, X: np.ndarray, meta: dict):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(path, X=X, meta=meta_to_string(meta))
    print(f"[INFO] Saved features NPZ: {path}  shape={X.shape}")

def load_features_npz(path: str) -> Tuple[np.ndarray, Optional[dict]]:
    z = np.load(path, allow_pickle=False)
    X = z["X"]
    meta = None
    if "meta" in z:
        import json
        meta = json.loads(str(z["meta"]))
    print(f"[INFO] Loaded features NPZ: {path}  shape={X.shape}")
    return X, meta

def _featurize_trajectory(task: Dict[str, Any]) -> Dict[str, Any]:
    """Read one DCD once and compute every requested featurization (process worker)."""
    traj = quiet_md_load(task["dcd"], top=task["top"])
    if task["stride"] != 1:
        traj = traj[::task["stride"]]
    result = {"n_frames": traj.n_frames}
    primary = task.get("primary")
    if primary is not None:
        if primary["mode"] == "distances":
            result["primary"] = features_distances(traj, primary["atom_pairs"])
        else:
            result["primary"] = features_internal_zmat(traj, primary["atoms"], scheme=primary["scheme"])
    vcn = task.get("vcn")
    if vcn is not None:
        # VCN inputs must equal what VCN computes from the box-free diffusion export
        # and from generated frames, so no minimum-image convention here.
        traj.unitcell_vectors = None
        _, result["vcn"] = get_minimal_internal_coordinates(
            traj, [index + 1 for index in vcn["atoms"]], scheme=vcn["scheme"]
        )
    return result


def _count_frames(dcd_path: str, stride: int) -> int:
    with filter_dcdplugin_messages():
        with md.open(dcd_path) as handle:
            n_frames = len(handle)
    return len(range(0, n_frames, stride))


def _featurize_all(tasks: List[Dict[str, Any]], num_workers: Optional[int]) -> List[Dict[str, Any]]:
    """Featurize trajectories in order, in parallel processes when worthwhile.

    Processes, not threads: the DCD message filter redirects process-wide descriptors.
    """
    if num_workers is None:
        num_workers = min(8, len(os.sched_getaffinity(0)))
    num_workers = max(1, min(int(num_workers), len(tasks)))
    if num_workers == 1:
        return [_featurize_trajectory(task) for task in tqdm(tasks)]
    print(f"[INFO] Featurizing {len(tasks)} trajectories with {num_workers} processes")
    context = multiprocessing.get_context("spawn")  # safe if the parent holds CUDA/threads
    with ProcessPoolExecutor(max_workers=num_workers, mp_context=context) as pool:
        return list(tqdm(pool.map(_featurize_trajectory, tasks), total=len(tasks)))


def load_or_compute_features_with_cache(
    *,
    cfg: dict,
    pairs: List[Tuple[str, str]],
    top_path: str,
    stride: int,
    allow_skip_first: bool,
    strict: bool,
    feat_mode: str,
    # internal_zmat support
    zmat_atom_order: Optional[List[int]],
    # distances support
    atom_pairs: Optional[List[List[int]]],
    # lag support (if you added lag)
    lag: int = 1,
    # dedicated VCN featurization: {"cfg", "atoms", "scheme"}
    vcn_spec: Optional[dict] = None,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    pd.DataFrame,
    List[Tuple[str, str]],
    List[int],
    Optional[Tuple[np.ndarray, List[str]]],
]:
    """
    Returns:
      X_all, CV_all, seg_start, seg_end, df_save_all, used_pairs, nframes_each, vcn_features
    ``vcn_features`` is (values, labels) when ``vcn_spec`` is given, else None.
    Each DCD is read at most once; trajectories with nothing left to compute
    (cached or colvars features) are only counted.
    """
    feats_cfg = cfg.get("features", {})
    cache_cfg = feats_cfg.get("cache", {})
    cache_enabled = bool(cache_cfg.get("enabled", False))
    cache_format = str(cache_cfg.get("format", "csv")).lower()
    cache_path = cache_cfg.get("path", None)
    policy = str(cache_cfg.get("policy", "write_if_missing"))
    from_colvars = feat_mode == "colvars"
    if from_colvars:
        cache_enabled_primary = False  # nothing expensive to cache
    else:
        cache_enabled_primary = cache_enabled

    # --- Decide cache action ---
    cache_exists = cache_enabled_primary and cache_path and os.path.exists(cache_path)
    force_recompute = (policy == "force_recompute")
    require_cache = (feat_mode == "internal_zmat_cached")
    if require_cache and not cache_exists:
        raise SystemExit("features.mode=internal_zmat_cached but cache file not found.")

    # meta for validation
    meta_expected = None if from_colvars else cache_meta_dict(
        mode=("internal_zmat" if feat_mode in ("internal_zmat", "internal_zmat_cached") else feat_mode),
        cfg_features=feats_cfg,
        top_path=top_path,
        stride=stride,
        lag=lag,
        pairs=pairs,
    )

    # ---- cached blocks ----
    X_cached = None
    if cache_exists and (require_cache or not force_recompute):
        print(f"[INFO] Loading features from cache: {cache_path}")
        loader = load_features_npz if cache_format == "npz" else load_features_csv
        X_cached, meta = loader(cache_path)
        if meta is None or meta_to_string(meta) != meta_to_string(meta_expected):
            if require_cache:
                raise SystemExit(
                    "Cached features were created with a different feature schema or config. "
                    "Use features.mode=internal_zmat and cache.policy=force_recompute first."
                )
            print("[INFO] Feature cache schema/config changed; recomputing the cache.")
            X_cached = None

    vcn_cached = vcn_cache_path = vcn_meta = None
    if vcn_spec is not None and cache_enabled and cache_path:
        vcn_cache_path = os.path.splitext(cache_path)[0] + ".vcn_features.npz"
        vcn_meta = cache_meta_dict("internal_zmat", vcn_spec["cfg"], top_path, stride, lag, pairs)
        if os.path.exists(vcn_cache_path) and not force_recompute:
            Xc, meta = load_features_npz(vcn_cache_path)
            if meta is not None and meta_to_string(meta) == meta_to_string(vcn_meta):
                vcn_cached = Xc

    primary_task = None
    if not from_colvars and X_cached is None:
        primary_task = {
            "mode": "distances" if feat_mode == "distances" else "internal_zmat",
            "atoms": zmat_atom_order,
            "atom_pairs": atom_pairs,
            "scheme": feats_cfg.get("internal_zmat", {}).get("scheme"),
        }
        if feat_mode not in ("internal_zmat", "internal_zmat_cached", "distances"):
            raise SystemExit(f"Unknown features.mode: {feat_mode}")
    vcn_task = None
    if vcn_spec is not None and vcn_cached is None:
        vcn_task = {"atoms": vcn_spec["atoms"], "scheme": vcn_spec["scheme"]}

    colvars_cfg = dict(feats_cfg.get("colvars") or {})
    if from_colvars and not colvars_cfg.get("columns"):
        cv = cfg["colvars"]["cv"]
        colvars_cfg["columns"] = [cv] if isinstance(cv, str) else list(cv)

    # --- one pass over the DCD files ---
    if primary_task is None and vcn_task is None:
        results = [{"n_frames": _count_frames(dcd, stride)} for dcd, _ in pairs]
    else:
        tasks = [
            {"dcd": dcd, "top": top_path, "stride": stride, "primary": primary_task, "vcn": vcn_task}
            for dcd, _ in pairs
        ]
        results = _featurize_all(tasks, feats_cfg.get("num_workers"))

    CV_list, X_list, vcn_list = [], [], []
    seg_start_list, seg_end_list = [], []
    nframes_each = []
    used_pairs = []
    df_save_list = []

    offset = 0
    for pair_index, ((dcd_path, col_path), result) in enumerate(zip(pairs, results)):
        n_frames = result["n_frames"]
        df = read_colvars_traj(col_path)
        if stride != 1:
            df = df.iloc[::stride].reset_index(drop=True)

        df2, action = maybe_align_colvars(df, n_frames, allow_skip_first)
        if action == "mismatch":
            msg = f"[WARN] mismatch -> skipped: dcd={n_frames} colvars={len(df)} | {dcd_path}"
            if strict:
                raise SystemExit(msg)
            print(msg)
            continue

        cv_cols = cfg["colvars"]["cv"]
        if isinstance(cv_cols, str):
            cv_cols = [cv_cols]
        for c in cv_cols:
            if c not in df2.columns:
                raise SystemExit(f"CV column '{c}' not in {col_path}.")

        # --- CVs for PMF (as before) ---
        CV = df2[cv_cols].to_numpy(dtype=np.float64)

        # --- Full colvars for output CSV ---
        save_cols = cfg.get("colvars", {}).get("save_cols", "all")
        if save_cols == "all":
            cols_out = dedup_columns_keep_first(list(df2.columns))
        else:
            cols_out = list(save_cols)

        # ensure requested columns exist
        missing = [c for c in cols_out if c not in df2.columns]
        if missing:
            raise SystemExit(f"Requested colvars.save_cols missing in {col_path}: {missing}")

        df_save = df2[cols_out].copy()

        nF = CV.shape[0]
        if nF < 2:
            continue

        # segments with lag
        L = int(lag)
        if nF <= L:
            print(f"[WARN] too short for lag={L} -> skipped: {dcd_path}")
            continue

        df_save.insert(0, "trajectory_frame", np.arange(nF, dtype=np.int64))
        df_save.insert(0, "trajectory_id", pair_index)

        starts = np.arange(0, nF - L, dtype=np.int64) + offset
        ends = starts + L
        seg_start_list.append(starts)
        seg_end_list.append(ends)

        if from_colvars:
            X_list.append(features_colvars(df2, colvars_cfg)[0])
        elif primary_task is not None:
            X_list.append(result["primary"])
        if vcn_task is not None:
            vcn_list.append(result["vcn"])

        CV_list.append(CV)
        nframes_each.append(nF)
        used_pairs.append((dcd_path, col_path))
        df_save_list.append(df_save)
        offset += nF

    if not used_pairs:
        raise SystemExit("No usable segments after alignment checks.")

    CV_all = np.concatenate(CV_list, axis=0)
    df_save_all = pd.concat(df_save_list, ignore_index=True)
    seg_start = np.concatenate(seg_start_list, axis=0)
    seg_end = np.concatenate(seg_end_list, axis=0)

    def check_rows(block):
        if block.shape[0] != offset:
            raise SystemExit(f"Feature rows ({block.shape[0]}) != total frames from colvars ({offset}). "
                             "Cache does not match current dataset.")
        return block

    if X_cached is not None:
        X_all = check_rows(X_cached)
    else:
        X_all = check_rows(np.concatenate(X_list, axis=0))
        if cache_enabled_primary and cache_path:
            saver = save_features_npz if cache_format == "npz" else save_features_csv
            saver(cache_path, X_all, meta_expected)

    vcn_features = None
    if vcn_spec is not None:
        if vcn_cached is not None:
            X_vcn = check_rows(vcn_cached)
        else:
            X_vcn = check_rows(np.concatenate(vcn_list, axis=0))
            if vcn_cache_path:
                save_features_npz(vcn_cache_path, X_vcn, vcn_meta)
        # Labels depend only on the atom indices; evaluate them on a single dummy frame.
        topology = quiet_md_load_topology(top_path)
        dummy = md.Trajectory(
            np.random.default_rng(0).random((1, topology.n_atoms, 3)).astype(np.float32), topology
        )
        with contextlib.redirect_stdout(io.StringIO()):  # no geometry warnings for dummy data
            labels, _ = get_minimal_internal_coordinates(
                dummy, [index + 1 for index in vcn_spec["atoms"]], scheme=vcn_spec["scheme"]
            )
        vcn_features = (X_vcn, labels)

    return X_all, CV_all, seg_start, seg_end, df_save_all, used_pairs, nframes_each, vcn_features

# =========================================================
# === Mismatch report ===
# =========================================================

def check_mismatch_report(pairs, top, stride, allow_skip_first):
    rows = []
    for dcd_path, col_path in pairs:
        traj = quiet_md_load(dcd_path, top=top)
        df = read_colvars_traj(col_path)
        if stride != 1:
            traj = traj[::stride]
            df = df.iloc[::stride].reset_index(drop=True)

        nF = traj.n_frames
        nC = len(df)
        aligned, action = maybe_align_colvars(df, nF, allow_skip_first)
        ok = (len(aligned) == nF) and (action in ("ok", "skip_first_colvars"))
        rows.append([dcd_path, col_path, nF, nC, action, len(aligned), ok])

    rep = pd.DataFrame(rows, columns=["dcd", "colvars", "dcd_frames", "colvars_rows", "action", "aligned_rows", "ok"])
    print(rep[["dcd_frames","colvars_rows","action","aligned_rows","ok","dcd","colvars"]].to_string(index=False))
    bad = rep[~rep["ok"]]
    print(f"\n[INFO] total pairs: {len(rep)}, ok: {int(rep['ok'].sum())}, bad: {len(bad)}")


def _atom_label(atom) -> str:
    residue = atom.residue
    return (
        f"atom {atom.index} ({residue.segment_id or '-'}:{residue.name}"
        f"{residue.resSeq}:{atom.name})"
    )


def select_diffusion_atoms(
    topology: "md.Topology",
    atomselect: Optional[str],
    reference: Optional["md.Topology"] = None,
) -> np.ndarray:
    """Return the ordered RiteWeight-topology atoms exported for diffusion.

    ``reference`` is the topology the current diffusion model was trained on.
    Without ``atomselect``, its atoms are located in ``topology`` in order by
    segment ID (when both define the same IDs), residue number and atom name,
    so ligands and nonstandard residues such as lipidated cysteines are kept.
    An explicit ``atomselect`` must select exactly those atoms. Without a
    reference, a null ``atomselect`` exports every atom.
    """
    if atomselect:
        atom_indices = topology.select(atomselect)
        if len(atom_indices) == 0:
            raise ValueError(f"Diffusion atom selection matched no atoms: {atomselect!r}")
        if reference is None:
            return atom_indices
    elif reference is None:
        return np.arange(topology.n_atoms, dtype=int)

    source_atoms = list(topology.atoms)
    reference_atoms = list(reference.atoms)
    reference_segments = {atom.residue.segment_id for atom in reference_atoms}
    use_segment = "" not in reference_segments and reference_segments <= {
        atom.residue.segment_id for atom in source_atoms
    }

    def key(atom):
        residue = atom.residue
        segment = residue.segment_id if use_segment else None
        return segment, residue.resSeq, atom.name

    source_keys = [key(atom) for atom in source_atoms]
    reference_keys = [key(atom) for atom in reference_atoms]
    requirement = (
        "The diffusion export must contain the atoms of the diffusion model's "
        "training topology (RiteWeight.outputs.diffusion.reference_topology) "
        "in the same order"
    )
    if atomselect:
        selected_keys = [source_keys[index] for index in atom_indices]
        if selected_keys != reference_keys:
            mismatch = next(
                (
                    index
                    for index, (selected, expected) in enumerate(
                        zip(selected_keys, reference_keys)
                    )
                    if selected != expected
                ),
                min(len(selected_keys), len(reference_keys)),
            )
            selected = (
                _atom_label(source_atoms[atom_indices[mismatch]])
                if mismatch < len(atom_indices)
                else "nothing"
            )
            expected = (
                _atom_label(reference_atoms[mismatch])
                if mismatch < len(reference_atoms)
                else "nothing"
            )
            raise ValueError(
                f"RiteWeight.outputs.diffusion.atomselect {atomselect!r} selects "
                f"{len(atom_indices)} atoms, but the reference has "
                f"{reference.n_atoms}; at position {mismatch} it selects "
                f"{selected} where the reference has {expected}. {requirement}; "
                "set atomselect to null to match them automatically."
            )
        return atom_indices

    matched = []
    position = 0
    for reference_atom, reference_key in zip(reference_atoms, reference_keys):
        while position < len(source_keys) and source_keys[position] != reference_key:
            position += 1
        if position == len(source_keys):
            raise ValueError(
                f"Reference {_atom_label(reference_atom)} has no match after the "
                f"previously matched atoms in the RiteWeight topology. {requirement}, "
                "with the same segment IDs, residue numbers and atom names."
            )
        matched.append(position)
        position += 1
    return np.asarray(matched, dtype=int)


def write_diffusion_training_data(
    *,
    used_pairs: List[Tuple[str, str]],
    expected_frames: List[int],
    top_path: str,
    stride: int,
    atomselect: Optional[str],
    alignment_atomselect: str,
    dcd_path: str,
    topology_path: str,
    chunk_size: int,
    reference_path: Optional[str] = None,
    reference_topology_path: Optional[str] = None,
):
    """RMSD-align RiteWeight frames, then write a selected DCD and PSF.

    With a reference topology, the PSF reproduces the diffusion model's
    training topology, so a warm-started model sees identical names and bonds.
    """
    check_diffusion_topology_path(topology_path)
    topology = quiet_md_load_topology(top_path)
    reference_topology = (
        quiet_md_load_topology(reference_topology_path)
        if reference_topology_path
        else None
    )
    atom_indices = select_diffusion_atoms(topology, atomselect, reference_topology)

    alignment_indices = topology.select(alignment_atomselect)
    if len(alignment_indices) < 3:
        raise ValueError(
            "Diffusion RMSD alignment needs at least three atoms; "
            f"{alignment_atomselect!r} matched {len(alignment_indices)}."
        )

    if reference_path:
        if not os.path.isfile(reference_path):
            raise FileNotFoundError(
                f"Canonical diffusion reference not found: {reference_path}"
            )
        # Only the coordinates are used: the canonical atoms follow the model
        # topology, which the PDB stores with truncated residue names.
        reference = quiet_md_load(reference_path)
        if reference.n_atoms != len(atom_indices):
            raise ValueError(
                f"Canonical diffusion reference {reference_path} has "
                f"{reference.n_atoms} atoms, but the diffusion export has "
                f"{len(atom_indices)}."
            )
        export_position = {
            int(source_index): position
            for position, source_index in enumerate(atom_indices)
        }
        alignment_indices = np.asarray(
            [int(index) for index in alignment_indices if int(index) in export_position],
            dtype=int,
        )
        if len(alignment_indices) < 3:
            raise ValueError(
                "Fewer than three alignment atoms are part of the diffusion "
                "export and its canonical reference."
            )
        reference_alignment_indices = np.asarray(
            [export_position[int(index)] for index in alignment_indices], dtype=int
        )
    else:
        reference = quiet_md_load_frame(used_pairs[0][0], 0, top=top_path)
        reference_alignment_indices = alignment_indices
    if reference.n_frames != 1:
        raise RuntimeError("Could not load the diffusion RMSD reference frame.")

    os.makedirs(os.path.dirname(dcd_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(topology_path) or ".", exist_ok=True)
    save_psf(
        topology.subset(atom_indices)
        if reference_topology is None
        else reference_topology,
        topology_path,
    )
    total_frames = 0

    with md.formats.DCDTrajectoryFile(
        dcd_path, mode="w", force_overwrite=True
    ) as writer:
        for (dcd_source, _), expected in zip(used_pairs, expected_frames):
            source_frames = 0
            for chunk in quiet_md_iterload(
                dcd_source,
                top=top_path,
                chunk=max(int(chunk_size), 1),
                stride=max(int(stride), 1),
            ):
                # Calculate the rigid fit from the alignment selection, then
                # apply that transform to every atom before selecting output.
                chunk.superpose(
                    reference,
                    atom_indices=alignment_indices,
                    ref_atom_indices=reference_alignment_indices,
                )
                selected = chunk.atom_slice(atom_indices)
                if selected.unitcell_lengths is None:
                    writer.write(selected.xyz * 10.0)  # MDTraj stores xyz in nm; DCD writer expects Å.
                else:
                    writer.write(
                        selected.xyz * 10.0,
                        cell_lengths=selected.unitcell_lengths * 10.0,
                        cell_angles=selected.unitcell_angles,
                    )
                source_frames += selected.n_frames
                total_frames += selected.n_frames

            if source_frames != expected:
                raise RuntimeError(
                    f"Diffusion DCD frame mismatch for {dcd_source}: "
                    f"wrote {source_frames}, expected {expected}."
                )

    if not total_frames:
        raise RuntimeError("No trajectory frames were available for diffusion output.")
    print(
        f"[OK] Saved diffusion training trajectory: {dcd_path} "
        f"({total_frames} frames, {len(atom_indices)} atoms)"
    )
    print(
        "[OK] RMSD-aligned diffusion frames using "
        f"{len(alignment_indices)} atoms from {alignment_atomselect!r}"
    )
    print(f"[OK] Saved matching diffusion topology: {topology_path}")
    return total_frames, len(atom_indices)


# =========================================================
# === Main ===
# =========================================================

def load_yaml(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    return normalize_config_aliases({"RiteWeight": loaded})["RiteWeight"]

def run_riteweight(cfg: Dict, check_mismatch: bool = False):

    roots = cfg.get("folders", [])
    if not roots:
        raise SystemExit("config.yaml must define 'folders: [..]'")

    dcd_pattern = cfg.get("dcd_pattern")
    colvars_pattern = cfg.get("colvars_pattern")
    if not dcd_pattern:
        dcd_pattern = f"*{cfg.get('match_dcd', '')}*.dcd"
    if not colvars_pattern:
        colvars_pattern = f"*{cfg.get('match_colvars', '')}*.colvars.traj"
    tag_re = cfg.get("tag_regex", r"([AB])")

    top_path = cfg["io"]["topology"]
    out = cfg["io"].get("out", "rw_out")
    stride = int(cfg["io"].get("stride", 1))
    output_cfg = cfg.get("outputs", {})

    allow_skip_first = bool(cfg.get("pairing", {}).get("allow_skip_first_colvars", True))
    strict = bool(cfg.get("pairing", {}).get("strict", False))

    pairs = find_pairs_dcd_colvars(
        roots, dcd_pattern, colvars_pattern, tag_re=tag_re
    )
    print(f"[INFO] Found {len(pairs)} (dcd,colvars) pairs across folders.")

    if check_mismatch:
        check_mismatch_report(pairs, top=top_path, stride=stride, allow_skip_first=allow_skip_first)
        return

    os.makedirs(out, exist_ok=True)

    # CV settings
    cv_cols = cfg["colvars"]["cv"]
    # --- colvars output controls ---
    save_cols = cfg.get("colvars", {}).get("save_cols", "all")
    periodic_cols = cfg.get("colvars", {}).get("periodic_cols", [])
    periodic_cols = [periodic_cols] if isinstance(periodic_cols, str) else list(periodic_cols)

    # --- committor label controls ---
    lab_cfg = cfg.get("committor_labels", {})
    label_enabled = bool(lab_cfg.get("enabled", False))
    if label_enabled:
        cvs_to_label = lab_cfg["cvs_to_label"]
        basin_A = lab_cfg["basin_A"]
        basin_B = lab_cfg["basin_B"]
        basin_size = lab_cfg["basin_size"]
        if not cvs_to_label or basin_A is None or basin_B is None or basin_size is None:
            raise ValueError(
                "Enabled committor labels require cvs_to_label, basin_A, "
                "basin_B, and basin_size."
            )
        if len(basin_A) != len(cvs_to_label) or len(basin_B) != len(cvs_to_label):
            raise ValueError("Committor basin centers must match cvs_to_label dimensions.")
        basin_size_B = lab_cfg.get("basin_size_B")
        for key, size in (("basin_size", basin_size), ("basin_size_B", basin_size_B)):
            if size is not None and not np.isscalar(size) and len(size) != len(cvs_to_label):
                raise ValueError(f"committor_labels.{key} has the wrong dimension.")
        k_pref = float(lab_cfg.get("k_prefactor", 1.0))
        angle_unit = str(lab_cfg.get("angle_unit", "degree")).lower()
        determine_AB = determine_AB_functor(basin_A, basin_B, basin_size, basin_size_B)


    if isinstance(cv_cols, str):
        cv_cols = [cv_cols]
    if len(cv_cols) not in (1, 2):
        raise SystemExit("colvars.cv must be 1 or 2 columns.")

    bins = cfg["colvars"].get("bins", 200)
    T_K = float(cfg["colvars"].get("temperature_K", 300.0))
    xlim = cfg["colvars"].get("xlim", None)
    ylim = cfg["colvars"].get("ylim", None)
    periodicities = cfg["colvars"].get("periodicities", [0] * len(cv_cols))

    # PMF output
    pmf_cfg = cfg.get("pmf_output", {})
    pmf_enabled = bool(pmf_cfg.get("enabled", False))
    pmf_filename = pmf_cfg.get("filename", "pmf.dat")
    F_max = pmf_cfg.get("F_max", None)
    sigma_bins = pmf_cfg.get("sigma_bins", None)
    scaled_bins = pmf_cfg.get("scaled_bins", None)
    scaled_filename = pmf_cfg.get("scaled_filename", "pmf_scaled.dat")

    # Features settings
    feat_mode = cfg["features"]["mode"]
    atom_pairs = cfg["features"].get("distances", {}).get("atom_pairs", None)
    internal_cfg = cfg["features"].get("internal_zmat", {})

    # RiteWeight params
    rw = cfg["riteweight"]
    n_clusters = int(rw["n_clusters"])
    n_iter = int(rw.get("n_iter", 200))
    tol = float(rw.get("tol", 1e-6))
    tol_window = int(rw.get("tol_window", 5))
    avg_last = int(rw.get("avg_last", 20))
    seed = int(rw.get("seed", 2026))
    lag = int(rw.get("lag", 50))

    # We resolve atomselect based on topology once (deterministic).
    top_for_sel = quiet_md_load_topology(top_path)

    zmat_atom_order: Optional[List[int]] = None
    zmat_scheme = zmatrix_scheme_name(internal_cfg.get("scheme"))
    if feat_mode in ("internal_zmat", "internal_zmat_cached"):
        zmat_atom_order = resolve_zmat_atoms(top_for_sel, internal_cfg)
        print(f"[INFO] internal_zmat atoms (N={len(zmat_atom_order)}): {zmat_atom_order}")
        print(f"[INFO] {zmatrix_banner(zmat_scheme)}")
    # Standardize features for the cluster partition (default: on, except for the legacy scheme).
    standardize = rw.get("standardize_features")
    if standardize is None:
        standardize = zmat_scheme == "sequential" or feat_mode in ("distances", "colvars")
    standardize = bool(standardize)

    # Optional VCN featurization, independent of the RiteWeight one.
    vcn_cfg = output_cfg.get("vcn", {})
    vcn_spec = None
    vcn_features_cfg = resolve_vcn_features(cfg) if bool(vcn_cfg.get("enabled", True)) else None
    if vcn_features_cfg is not None:
        vcn_internal = vcn_features_cfg["internal_zmat"]
        vcn_spec = {
            "cfg": vcn_features_cfg,
            "atoms": resolve_zmat_atoms(top_for_sel, vcn_internal),
            "scheme": zmatrix_scheme_name(vcn_internal.get("scheme")),
        }
        print(f"[INFO] VCN features: internal_zmat on {len(vcn_spec['atoms'])} atoms")
        print(f"[INFO] {zmatrix_banner(vcn_spec['scheme'])}")

    # Check the diffusion export before the expensive featurization step.
    diffusion_cfg = output_cfg.get("diffusion", {})
    diffusion_enabled = bool(diffusion_cfg.get("enabled", True))
    if diffusion_enabled:
        check_diffusion_topology_path(
            diffusion_cfg.get("topology", "diffusion_training.psf")
        )
        reference_topology_path = diffusion_cfg.get("reference_topology")
        diffusion_atoms = select_diffusion_atoms(
            top_for_sel,
            diffusion_cfg.get("atomselect"),
            quiet_md_load_topology(reference_topology_path)
            if reference_topology_path
            else None,
        )
        print(f"[INFO] diffusion export atoms: {len(diffusion_atoms)}")
        if vcn_spec is not None:
            outside = set(vcn_spec["atoms"]) - {int(i) for i in diffusion_atoms}
            if outside:
                raise ValueError(
                    f"{len(outside)} vcn_features atoms are not in the diffusion export; "
                    "VCN could not be evaluated on generated frames."
                )


    (
        X_all,
        CV_all,
        seg_start,
        seg_end,
        df_save_all,
        used_pairs,
        nframes_each,
        vcn_features,
    ) = load_or_compute_features_with_cache(
        cfg=cfg,
        pairs=pairs,
        top_path=top_path,
        stride=stride,
        allow_skip_first=allow_skip_first,
        strict=strict,
        feat_mode=feat_mode,
        zmat_atom_order=zmat_atom_order,
        atom_pairs=atom_pairs,
        lag=lag,
        vcn_spec=vcn_spec,
    )

    if standardize:
        pairs_sc = (sincos_column_pairs(len(zmat_atom_order), zmat_scheme)
                    if feat_mode in ("internal_zmat", "internal_zmat_cached") else [])
        if feat_mode == "colvars":
            periodic = set((cfg["features"].get("colvars") or {}).get("periodic") or [])
            columns = (cfg["features"].get("colvars") or {}).get("columns") or cv_cols
            width = 0
            for column in columns:
                if column in periodic:
                    pairs_sc.append((width, width + 1))
                width += 2 if column in periodic else 1
        X_cluster = standardize_for_clustering(X_all, pairs_sc)
        print(f"[INFO] RiteWeight clustering on standardized features "
              f"({X_all.shape[1]} columns, {len(pairs_sc)} sin/cos pairs scaled jointly)")
    else:
        X_cluster = X_all
        print("[INFO] RiteWeight clustering on raw feature values (standardize_features: false)")

    res = riteweight(
        X_cluster, seg_start, seg_end,
        n_clusters=n_clusters, n_iter=n_iter,
        tol=tol, tol_window=tol_window,
        avg_last=avg_last, seed=seed
    )

    # The legacy PMF branch is an equilibrium observable, so use the symmetric
    # start/end marginal rather than the transition-origin-only weights.
    fel_frame_map = np.flatnonzero(res.w_frame_fel > 0.0)
    CV_use = CV_all[fel_frame_map]
    w_use = res.w_frame_fel[fel_frame_map]

    # save weights

    # w_frame_full = np.zeros(X_all.shape[0], dtype=np.float64)
    # w_frame_full[res.frame_map] = w_use
    # np.savetxt(os.path.join(out, "frame_weights.csv"),
    #            np.column_stack([np.arange(X_all.shape[0]), w_frame_full]),
    #            delimiter=",", header="frame_index,weight", comments="")
    # --- frame weights (full length, zeros for frames not used as segment starts) ---
    w_frame_full = res.w_frame_transition
    w_frame_fel = res.w_frame_fel

    # --- build output table ---
    out_df = df_save_all.copy()
    if len(out_df) != len(w_frame_full):
        raise RuntimeError(
            f"RiteWeight output alignment failed: table rows={len(out_df)}, "
            f"weights={len(w_frame_full)}."
        )
    out_df.insert(0, "frame", np.arange(len(out_df), dtype=np.int64))
    # ``weight`` remains the transition-origin weight expected by the VCN
    # pipeline.  FEL estimation reads ``fel_weight`` by default.
    out_df["transition_weight"] = w_frame_full
    out_df["fel_weight"] = w_frame_fel
    out_df["weight"] = w_frame_full

    # --- periodic sin/cos columns ---
    if periodic_cols:
        # sin/cos assume degrees by default (like your reference script)
        if "angle_unit" in locals() and angle_unit == "radian":
            scale = 1.0
        else:
            scale = np.pi / 180.0
        for cv in periodic_cols:
            if cv not in out_df.columns:
                print(f"[WARN] periodic_cols '{cv}' not found in saved colvars columns; skip sin/cos.")
                continue
            out_df[f"s{cv}"] = np.sin(out_df[cv].to_numpy(dtype=float) * scale)
            out_df[f"c{cv}"] = np.cos(out_df[cv].to_numpy(dtype=float) * scale)

    # --- committor training A/B labels ---
    if label_enabled:
        miss = [c for c in cvs_to_label if c not in out_df.columns]
        if miss:
            raise SystemExit(f"committor_labels.cvs_to_label missing from saved columns: {miss}. "
                            f"Add them to colvars.save_cols or set save_cols: all")

        pos = out_df[cvs_to_label].to_numpy(dtype=float)
        states = np.apply_along_axis(determine_AB, 1, pos)
        out_df["state"] = states
        out_df["label"] = pd.Series(states).map({"A": 0, "B": 1, "M": -1}).to_numpy(dtype=int)
        out_df["center"] = pd.Series(states).map({"A": 0.0, "B": 1.0, "M": -1.0}).to_numpy(dtype=float)
        out_df["Ka"] = np.where(states == "A", k_pref, 0.0)
        out_df["Kb"] = np.where(states == "B", k_pref, 0.0)

    # --- write CSV ---
    frame_csv_path = os.path.join(out, output_cfg.get("frame_csv", "frame_weights.csv"))
    out_df.to_csv(frame_csv_path, index=False)
    print(f"[OK] Saved extended frame weights + colvars (+ labels) to: {frame_csv_path}")

    segment_csv_path = os.path.join(out, output_cfg.get("segment_csv", "segment_weights.csv"))
    np.savetxt(segment_csv_path,
               np.column_stack([np.arange(res.w_segment.size), res.w_segment]),
               delimiter=",", header="segment_index,weight", comments="")

    # Torch-native numeric table consumed directly by common.vcn_train.
    vcn_path = None
    if bool(vcn_cfg.get("enabled", True)):
        vcn_path = os.path.join(out, vcn_cfg.get("filename", "vcn_training.pt"))
        saved_columns = save_tensor_table(
            vcn_path,
            out_df,
            metadata={
                "source": "RiteWeight",
                "frame_csv": os.path.abspath(frame_csv_path),
                "topology": os.path.abspath(top_path),
                "stride": stride,
                "lag": lag,
                "feature_schema": feature_schema(internal_cfg.get("scheme")),
                "feature_mode": feat_mode,
                "feature_dimension": int(X_all.shape[1]),
                "feature_atomselect": internal_cfg.get("atomselect"),
            },
            features=None if vcn_features is None else {
                "values": vcn_features[0],
                "labels": vcn_features[1],
                "spec": {
                    "atomselect": vcn_spec["cfg"]["internal_zmat"].get("atomselect"),
                    "atom_order": vcn_spec["cfg"]["internal_zmat"].get("atom_order"),
                    "max_atoms": vcn_spec["cfg"]["internal_zmat"].get("max_atoms"),
                    "schema": feature_schema(vcn_spec["scheme"]),
                    "n_atoms": len(vcn_spec["atoms"]),
                },
            },
        )
        print(
            f"[OK] Saved VCN Torch training table: {vcn_path} "
            f"({len(out_df)} rows, {len(saved_columns)} numeric columns)"
        )

    # Aligned selected trajectory consumed directly by the diffusion trainer.
    diffusion_dcd_path = None
    diffusion_topology_path = None
    if diffusion_enabled:
        diffusion_dcd_path = os.path.join(
            out, diffusion_cfg.get("trajectory", "diffusion_training.dcd")
        )
        diffusion_topology_path = os.path.join(
            out, diffusion_cfg.get("topology", "diffusion_training.psf")
        )
        write_diffusion_training_data(
            used_pairs=used_pairs,
            expected_frames=nframes_each,
            top_path=top_path,
            stride=stride,
            atomselect=diffusion_cfg.get("atomselect"),
            alignment_atomselect=(
                diffusion_cfg.get("alignment_atomselect")
                or (vcn_spec and vcn_spec["cfg"]["internal_zmat"].get("atomselect"))
                or internal_cfg.get("atomselect")
                or diffusion_cfg.get("atomselect")
                or "all"
            ),
            reference_path=diffusion_cfg.get("reference_path"),
            reference_topology_path=diffusion_cfg.get("reference_topology"),
            dcd_path=diffusion_dcd_path,
            topology_path=diffusion_topology_path,
            chunk_size=int(diffusion_cfg.get("chunk_size", 1000)),
        )

    # convergence
    plt.figure()
    plt.plot(np.arange(1, len(res.delta_history) + 1), res.delta_history)
    plt.yscale("log")
    plt.xlabel("iteration")
    plt.ylabel("L1 change in segment weights")
    plt.tight_layout()
    convergence_path = os.path.join(
        out, output_cfg.get("convergence_plot", "convergence_delta.png")
    )
    plt.savefig(convergence_path, dpi=200)
    plt.close()

    output_paths = {
        "frame_csv": frame_csv_path,
        "segment_csv": segment_csv_path,
        "vcn_pt": vcn_path,
        "diffusion_dcd": diffusion_dcd_path,
        "diffusion_topology": diffusion_topology_path,
        "convergence_plot": convergence_path,
    }

    # Weighted FEL projection now lives in tools/felestimate.py. This optional
    # branch is retained only for compatibility with older RiteWeight configs.
    if not pmf_enabled:
        print(f"[OK] RiteWeight outputs written to: {out}")
        return output_paths

    # build PMF/FEL
    kT = KB_KCAL_PER_MOL_K * T_K

    if len(cv_cols) == 1:
        x = CV_use[:, 0]
        nb = int(bins) if not isinstance(bins, (list, tuple)) else int(bins[0])
        P, centers, edges = weighted_hist_1d(x, w_use, bins=nb, xlim=xlim)
        F = fes_from_prob(P, T_K)
        if F_max is not None:
            F = np.minimum(F, float(F_max))
        F = gaussian_smooth_F(F, sigma_bins=sigma_bins, F_max=F_max)

        # save dat
        dat_path = os.path.join(out, pmf_filename)
        save_gromacs_like(dat_path, F, [edges], cv_cols, periodicities, xlim=xlim)
        save_scaled_pmf_if_requested(
            F=F,
            edges=[edges],
            cvs=cv_cols,
            periodicities=periodicities,
            xlim=xlim,
            ylim=None,
            out_dir=out,
            scaled_bins=scaled_bins,
            scaled_filename=scaled_filename,
        )

        # optional handy csv
        np.savetxt(os.path.join(out, "fes_1d.csv"),
                   np.column_stack([centers, P, F]),
                   delimiter=",", header=f"{cv_cols[0]}_center,prob,fes_kcal_per_mol", comments="")

    else:
        x, y = CV_use[:, 0], CV_use[:, 1]
        if isinstance(bins, (list, tuple)) and len(bins) == 2:
            nb = (int(bins[0]), int(bins[1]))
        else:
            nb = (200, 200)
        P, xcent, ycent, xedges, yedges = weighted_hist_2d(x, y, w_use, bins=nb, xlim=xlim, ylim=ylim)
        F = fes_from_prob(P, T_K)
        if F_max is not None:
            F = np.minimum(F, float(F_max))
        F = gaussian_smooth_F(F, sigma_bins=sigma_bins, F_max=F_max)

        dat_path = os.path.join(out, pmf_filename)
        save_gromacs_like(dat_path, F, [xedges, yedges], cv_cols, periodicities, xlim=xlim, ylim=ylim)

        save_scaled_pmf_if_requested(
            F=F,
            edges=[xedges, yedges],
            cvs=cv_cols,
            periodicities=periodicities,
            xlim=xlim,
            ylim=ylim,
            out_dir=out,
            scaled_bins=scaled_bins,
            scaled_filename=scaled_filename,
        )

        # optional grid csv
        XX, YY = np.meshgrid(xcent, ycent, indexing="ij")
        grid = np.column_stack([XX.ravel(), YY.ravel(), P.ravel(), F.ravel()])
        np.savetxt(os.path.join(out, "fes_2d_grid.csv"),
                   grid, delimiter=",",
                   header=f"{cv_cols[0]}_center,{cv_cols[1]}_center,prob,fes_kcal_per_mol",
                   comments="")

    print(f"[OK] Outputs written to: {out}")
    print(f"[OK] PMF dat written: {os.path.join(out, pmf_filename)} (and .pdf)")
    return output_paths


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="config.yaml")
    ap.add_argument("--check-mismatch", action="store_true", help="Only report mismatches and exit.")
    args = ap.parse_args(argv)
    run_riteweight(load_yaml(args.config), check_mismatch=args.check_mismatch)


if __name__ == "__main__":
    main()
