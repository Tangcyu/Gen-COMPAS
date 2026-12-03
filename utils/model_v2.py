"""Vector-Geometric Hierarchical Atom-GNN + Pair-Biased Residue Transformer.

Separate from the original ``utils/model.py`` (unchanged). Two modes:
  1. **Frame-aligned vector-geometric mode** (``se3_equivariant=False``, default
     for Gen-COMPAS RMSD-aligned trajectories, following AlphaFold 3's diffusion
     module design): uses isotropic 3D coordinates, 3D edge displacement vectors
     ``(x_i - x_j)``, Gaussian RBF distance features, explicit covalent 1-2 & 1-3
     edge types, AdaLN-Zero per-layer time conditioning, and interleaved
     Pair-Biased Residue Transformer blocks.
  2. **SE(3)-equivariant EGNN mode** (``se3_equivariant=True``, experimental and
     not yet validated): translation-invariant and SO(3)-rotation-equivariant,
     with local cross-product pseudovectors, for rotation-augmented/unaligned data.
- Fully vectorized batched k-NN (zero Python batch loops, zero ``torch.unique``
  GPU-CPU syncs) with automatic row chunking for large complexes (N > 2048).
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.embedding import SinusoidalEmbedding


class GaussianRBF(nn.Module):
    """Smooth Gaussian radial basis expansion for interatomic/inter-residue distances."""

    def __init__(self, num_rbf: int = 32, d_min: float = 0.0, d_max: float = 4.0) -> None:
        super().__init__()
        centers = torch.linspace(d_min, d_max, num_rbf)
        width = (d_max - d_min) / max(1, num_rbf - 1)
        self.register_buffer("centers", centers)
        self.register_buffer("gamma", torch.tensor(1.0 / (width * width), dtype=torch.float32))

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        diff = dist - self.centers
        return torch.exp(-self.gamma * (diff * diff))


def batched_knn_indices(
    x: torch.Tensor,
    k: int,
    *,
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Fully vectorized batched k-NN returning neighbor indices ``[B, N, K]``."""
    b_size, n_atoms, _ = x.shape
    eff_k = min(int(k), max(1, n_atoms - 1))
    if n_atoms <= 1:
        return torch.zeros((b_size, n_atoms, 1), device=x.device, dtype=torch.long)

    x_f = x.float()
    if n_atoms <= 2048:
        dist = torch.cdist(x_f, x_f)
        eye = torch.eye(n_atoms, device=x.device, dtype=torch.bool).unsqueeze(0)
        dist = dist.masked_fill(eye, float("inf"))
        return torch.topk(dist, eff_k, dim=-1, largest=False).indices

    chunks: List[torch.Tensor] = []
    for start in range(0, n_atoms, chunk_size):
        end = min(start + chunk_size, n_atoms)
        q = x_f[:, start:end, :]
        dist_c = torch.cdist(q, x_f)
        ar_c = torch.arange(end - start, device=x.device)
        dist_c[:, ar_c, ar_c + start] = float("inf")
        chunks.append(torch.topk(dist_c, eff_k, dim=-1, largest=False).indices)
    return torch.cat(chunks, dim=1)


def _build_local_chiral_frames(
    x: torch.Tensor,
    chiral_triples: torch.Tensor,
    has_chiral: torch.Tensor,
) -> torch.Tensor:
    """Compute per-atom SO(3)-equivariant chiral pseudovectors ``n_i [B, N, 3]``."""
    n_atoms = x.shape[1]
    if chiral_triples.numel() == 0:
        return torch.zeros_like(x)
    j_idx = chiral_triples[:, 0]
    k_idx = chiral_triples[:, 1]
    v1 = x[:, j_idx, :] - x
    v2 = x[:, k_idx, :] - x
    cross = torch.cross(v1, v2, dim=-1)
    norm = torch.linalg.norm(cross, dim=-1, keepdim=True).clamp_min(1e-6)
    return (cross / norm) * has_chiral.view(1, n_atoms, 1).to(x.dtype)


class AdaLNZero(nn.Module):
    """Adaptive LayerNorm with zero-initialized residual gate (DiT-style)."""

    def __init__(self, dim: int, time_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.proj = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, dim * 3))
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def modulate(self, h: torch.Tensor, t_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        shift, scale, gate = self.proj(t_emb).chunk(3, dim=-1)
        h_mod = self.norm(h) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return h_mod, gate.unsqueeze(1)


class VectorGeometricAtomBlock(nn.Module):
    """Vectorized atom-level message-passing block with 3D direction vectors, RBFs & AdaLN-Zero.

    Supports both frame-aligned 3D coordinate refinement (default, fast high-precision
    convergence on RMSD-aligned trajectories) and SE(3)-equivariant EGNN updates
    (``se3_equivariant=True``, experimental).
    """

    def __init__(
        self,
        node_dim: int,
        hidden_dim: int,
        time_dim: int,
        *,
        num_rbf: int = 32,
        num_edge_types: int = 3,
        se3_equivariant: bool = False,
    ) -> None:
        super().__init__()
        self.se3_equivariant = bool(se3_equivariant)
        self.adaln = AdaLNZero(node_dim, time_dim)
        self.rbf = GaussianRBF(num_rbf=num_rbf, d_min=0.0, d_max=4.0)
        self.edge_type_emb = nn.Embedding(num_edge_types, 8)

        # Frame-aligned mode includes raw unit 3D edge vector r_hat (3) + dist (1) + RBF + edge_type;
        # SE(3)-equivariant mode includes chiral dots (2) + dist (1) + RBF + edge_type.
        geo_dim = (num_rbf + 1 + 2 + 8) if self.se3_equivariant else (num_rbf + 1 + 3 + 8)
        self.edge_mlp = nn.Sequential(
            nn.Linear(node_dim * 2 + geo_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.edge_attn = nn.Linear(hidden_dim, 1)

        self.node_mlp = nn.Sequential(
            nn.Linear(node_dim + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, node_dim),
        )

        if self.se3_equivariant:
            self.coord_mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )
            self.chiral_mlp = nn.Sequential(
                nn.Linear(node_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )
            nn.init.zeros_(self.coord_mlp[-1].weight)
            nn.init.zeros_(self.coord_mlp[-1].bias)
            nn.init.zeros_(self.chiral_mlp[-1].weight)
            nn.init.zeros_(self.chiral_mlp[-1].bias)
            self.coord_time_gate = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, 1))
            nn.init.zeros_(self.coord_time_gate[-1].weight)
            nn.init.ones_(self.coord_time_gate[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        t_emb: torch.Tensor,
        nbr_idx: torch.Tensor,
        nbr_mask: torch.Tensor,
        nbr_edge_type: torch.Tensor,
        chiral_triples: torch.Tensor,
        has_chiral: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b_size, n_atoms, k_nbr = nbr_idx.shape
        h_mod, gate = self.adaln.modulate(h, t_emb)

        flat_idx = nbr_idx.reshape(b_size, n_atoms * k_nbr)
        x_j = torch.gather(x, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)).view(b_size, n_atoms, k_nbr, 3)
        h_j = torch.gather(
            h_mod, 1, flat_idx.unsqueeze(-1).expand(-1, -1, h_mod.shape[-1])
        ).view(b_size, n_atoms, k_nbr, h_mod.shape[-1])
        h_i = h_mod.unsqueeze(2).expand(-1, -1, k_nbr, -1)

        r_ij = x.unsqueeze(2) - x_j  # [B, N, K, 3]
        dist = torch.sqrt((r_ij * r_ij).sum(dim=-1, keepdim=True) + 1e-8)
        r_hat = r_ij / (dist + 1e-4)

        rbf_feat = self.rbf(dist)
        etype_feat = self.edge_type_emb(nbr_edge_type)
        if etype_feat.ndim == 3:
            etype_feat = etype_feat.unsqueeze(0).expand(b_size, -1, -1, -1)

        if self.se3_equivariant:
            n_vec = _build_local_chiral_frames(x.float(), chiral_triples, has_chiral).to(x.dtype)
            n_j = torch.gather(n_vec, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)).view(b_size, n_atoms, k_nbr, 3)
            n_i = n_vec.unsqueeze(2).expand(-1, -1, k_nbr, -1)
            chiral_i = (r_hat * n_i).sum(dim=-1, keepdim=True)
            chiral_j = (r_hat * n_j).sum(dim=-1, keepdim=True)
            edge_in = torch.cat([h_i, h_j, rbf_feat, dist, chiral_i, chiral_j, etype_feat], dim=-1)
        else:
            edge_in = torch.cat([h_i, h_j, rbf_feat, dist, r_hat, etype_feat], dim=-1)

        m_ij = self.edge_mlp(edge_in)

        mask_f = nbr_mask.unsqueeze(-1).to(m_ij.dtype)
        if mask_f.shape[0] == 1 and b_size > 1:
            mask_f = mask_f.expand(b_size, -1, -1, -1)

        attn_logits = self.edge_attn(m_ij).masked_fill(mask_f == 0, -1e4)
        attn_weights = torch.softmax(attn_logits, dim=2) * mask_f
        agg = (attn_weights * m_ij).sum(dim=2)

        h_next = h + gate * self.node_mlp(torch.cat([h_mod, agg], dim=-1))

        if not self.se3_equivariant:
            return x, h_next

        coord_weights = 2.0 * torch.tanh(0.5 * self.coord_mlp(m_ij)) * mask_f
        denom = mask_f.sum(dim=2).clamp_min(1.0)
        dx_radial = (coord_weights * r_hat).sum(dim=2) / denom
        dx_chiral = torch.tanh(self.chiral_mlp(h_mod)) * n_vec
        t_scale = self.coord_time_gate(t_emb).view(b_size, 1, 1)
        x_next = x + t_scale * (dx_radial + 0.25 * dx_chiral)
        x_next = x_next - x_next.mean(dim=1, keepdim=True)
        return x_next, h_next


class ResidueEquivariantUpdate(nn.Module):
    """Long-range SE(3)-equivariant coordinate update from atoms to all residue centroids.

    Local EGNN blocks only move atoms along unit vectors to their k nearest/bonded
    neighbours, with tanh-bounded weights averaged over neighbours, so they cannot
    express large or fold-level displacements. This block lets every atom ``i`` move
    along ``(x_i - X_J) / (|x_i - X_J| + 1)`` for every residue centroid ``X_J``, with an
    unbounded invariant weight ``w(h_i, pooled h_J, RBF(d_iJ))``. Translation invariant,
    rotation equivariant; the final linear layer is zero-initialised.
    """

    def __init__(self, node_dim: int, hidden_dim: int, time_dim: int, num_rbf: int = 16) -> None:
        super().__init__()
        self.rbf = GaussianRBF(num_rbf=num_rbf, d_min=0.0, d_max=6.0)
        self.atom_proj = nn.Linear(node_dim, hidden_dim)
        self.res_proj = nn.Linear(node_dim, hidden_dim, bias=False)
        self.dist_proj = nn.Linear(num_rbf, hidden_dim, bias=False)
        self.weight_mlp = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        nn.init.zeros_(self.weight_mlp[-1].weight)
        nn.init.zeros_(self.weight_mlp[-1].bias)
        self.time_gate = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, 1))
        nn.init.zeros_(self.time_gate[-1].weight)
        nn.init.ones_(self.time_gate[-1].bias)

    def forward(self, x: torch.Tensor, h: torch.Tensor, res_x: torch.Tensor, res_h: torch.Tensor,
                t_emb: torch.Tensor) -> torch.Tensor:
        rel = x.unsqueeze(2) - res_x.unsqueeze(1)                        # [B, N, R, 3]
        dist = torch.sqrt((rel * rel).sum(dim=-1, keepdim=True) + 1e-8)  # [B, N, R, 1]
        pre = (self.atom_proj(h).unsqueeze(2) + self.res_proj(res_h).unsqueeze(1)
               + self.dist_proj(self.rbf(dist).to(h.dtype)))
        w = self.weight_mlp(pre)                                          # [B, N, R, 1]
        dx = (w * rel / (dist + 1.0)).sum(dim=2) / float(res_x.shape[1]) ** 0.5
        x_next = x + self.time_gate(t_emb).view(-1, 1, 1) * dx
        return x_next - x_next.mean(dim=1, keepdim=True)


class ResidueTransformerBlock(nn.Module):
    """Residue-level Transformer with 3D pair-distance + sequence-separation attention bias."""

    def __init__(
        self,
        dim: int,
        time_dim: int,
        num_heads: int = 4,
        ffn_mult: int = 2,
        dropout: float = 0.05,
        pair_dim: int = 16,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({dim}) must be divisible by num_heads ({num_heads}).")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.adaln_attn = AdaLNZero(dim, time_dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.pair_bias = nn.Linear(pair_dim, num_heads, bias=False)
        self.dropout = float(dropout)

        self.adaln_ffn = AdaLNZero(dim, time_dim)
        ffn_hidden = dim * ffn_mult
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_hidden, dim),
        )

    def forward(
        self,
        res_h: torch.Tensor,
        t_emb: torch.Tensor,
        pair_feat: torch.Tensor,
    ) -> torch.Tensor:
        b_size, n_res, dim = res_h.shape

        h_mod, gate_attn = self.adaln_attn.modulate(res_h, t_emb)
        qkv = self.qkv(h_mod).view(b_size, n_res, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        bias = self.pair_bias(pair_feat).permute(0, 3, 1, 2).contiguous()
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).reshape(b_size, n_res, dim)
        res_h = res_h + gate_attn * self.out_proj(attn_out)

        h_mod2, gate_ffn = self.adaln_ffn.modulate(res_h, t_emb)
        res_h = res_h + gate_ffn * self.ffn(h_mod2)
        return res_h


class EnhancedDiffusionModel(nn.Module):
    """Hierarchical Vector-Geometric Atom-GNN + Pair-Biased Residue Transformer."""

    def __init__(
        self,
        num_atoms: int,
        topology,
        atom_types: List[str],
        *,
        node_feature_dim: int = 64,
        time_embedding_dim: int = 128,
        hidden_dim: int = 128,
        num_egnn_layers: int = 4,
        num_gat_layers: int = 2,
        residue_attn_heads: int = 4,
        k_neighbors: int = 16,
        num_rbf: int = 32,
        residue_ffn_mult: int = 2,
        dropout: float = 0.05,
        se3_equivariant: bool = False,
        se3_long_range: bool = False,
    ) -> None:
        super().__init__()
        self.num_atoms = int(num_atoms)
        self.node_feature_dim = int(node_feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.time_embedding_dim = int(time_embedding_dim)
        self.k_neighbors = int(k_neighbors)
        self.se3_equivariant = bool(se3_equivariant)

        self.unique_atom_types = sorted(set(atom_types))
        self.atom_type_map = {name: i for i, name in enumerate(self.unique_atom_types)}
        res_names = [atom.residue.name for atom in topology.atoms]
        self.unique_res_names = sorted(set(res_names))
        self.res_name_map = {name: i for i, name in enumerate(self.unique_res_names)}
        elem_syms = [
            atom.element.symbol if atom.element is not None else atom.name[:1]
            for atom in topology.atoms
        ]
        self.unique_elements = sorted(set(elem_syms))
        self.element_map = {sym: i for i, sym in enumerate(self.unique_elements)}

        self._build_topology_buffers(topology)

        # Rich atom identity embeddings
        self.residue_idx_emb = nn.Embedding(self.num_residues, node_feature_dim)
        self.residue_type_emb = nn.Embedding(len(self.unique_res_names), node_feature_dim)
        self.atom_type_emb = nn.Embedding(len(self.unique_atom_types), node_feature_dim)
        self.element_emb = nn.Embedding(len(self.unique_elements), node_feature_dim)
        if not self.se3_equivariant:
            self.coord_encoder = nn.Sequential(
                nn.Linear(3, node_feature_dim),
                nn.SiLU(),
                nn.Linear(node_feature_dim, node_feature_dim),
            )
        self.init_norm = nn.LayerNorm(node_feature_dim)

        # Shared timestep embedding injected into EVERY block via AdaLN-Zero
        self.time_sinusoid = SinusoidalEmbedding(time_embedding_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embedding_dim, time_embedding_dim),
            nn.SiLU(),
            nn.Linear(time_embedding_dim, time_embedding_dim),
        )

        # Atom-level blocks (interleaved around residue Transformer)
        self.num_egnn_layers = max(2, int(num_egnn_layers))
        self.egnn_layers = nn.ModuleList(
            [
                VectorGeometricAtomBlock(
                    node_dim=node_feature_dim,
                    hidden_dim=hidden_dim,
                    time_dim=time_embedding_dim,
                    num_rbf=num_rbf,
                    num_edge_types=3,
                    se3_equivariant=self.se3_equivariant,
                )
                for _ in range(self.num_egnn_layers)
            ]
        )

        # Global residue-level Transformer with 3D residue pair-distance + sequence-sep bias
        self.use_residue_attn = int(num_gat_layers) > 0 and self.num_residues > 1
        self.residue_insert_after = self.num_egnn_layers // 2 - 1
        if self.use_residue_attn:
            self.res_pair_rbf = GaussianRBF(num_rbf=16, d_min=0.0, d_max=6.0)
            self.seq_sep_max = 32
            self.seq_sep_emb = nn.Embedding(2 * self.seq_sep_max + 1, 16)
            self.res_pair_proj = nn.Linear(32, 16)

            self.res_in_proj = nn.Linear(node_feature_dim, hidden_dim)
            self.res_blocks = nn.ModuleList(
                [
                    ResidueTransformerBlock(
                        dim=hidden_dim,
                        time_dim=time_embedding_dim,
                        num_heads=residue_attn_heads,
                        ffn_mult=residue_ffn_mult,
                        dropout=dropout,
                        pair_dim=16,
                    )
                    for _ in range(int(num_gat_layers))
                ]
            )
            self.res_out_proj = nn.Linear(hidden_dim, node_feature_dim)
            self.res_merge_norm = nn.LayerNorm(node_feature_dim)

        # Optional long-range equivariant coordinate updates (SE(3) mode only); off by
        # default so existing SE(3) checkpoints load unchanged.
        self.se3_long_range = bool(se3_long_range) and self.se3_equivariant
        if self.se3_long_range:
            self.long_range_mid = ResidueEquivariantUpdate(node_feature_dim, hidden_dim, time_embedding_dim)
            self.long_range_out = ResidueEquivariantUpdate(node_feature_dim, hidden_dim, time_embedding_dim)

        if self.se3_equivariant:
            self.out_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        else:
            # Time-conditioned AdaLN final readout predicting zero-CoM velocity v
            self.final_norm = nn.LayerNorm(node_feature_dim, elementwise_affine=False)
            self.final_adaln = nn.Sequential(nn.SiLU(), nn.Linear(time_embedding_dim, node_feature_dim * 2))
            self.final_head = nn.Sequential(
                nn.Linear(node_feature_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 3),
            )
            nn.init.zeros_(self.final_head[-1].weight)
            nn.init.zeros_(self.final_head[-1].bias)

    def _build_topology_buffers(self, topology) -> None:
        self.topology = topology
        self.num_residues = int(topology.n_residues)
        n = int(topology.n_atoms)

        res_indices = torch.tensor(
            [atom.residue.index for atom in topology.atoms], dtype=torch.long
        )
        res_types = torch.tensor(
            [self.res_name_map[atom.residue.name] for atom in topology.atoms], dtype=torch.long
        )
        atom_types = torch.tensor(
            [self.atom_type_map[atom.name] for atom in topology.atoms], dtype=torch.long
        )
        elem_indices = torch.tensor(
            [
                self.element_map[
                    atom.element.symbol if atom.element is not None else atom.name[:1]
                ]
                for atom in topology.atoms
            ],
            dtype=torch.long,
        )

        self.register_buffer("residue_indices", res_indices)
        self.register_buffer("residue_types", res_types)
        self.register_buffer("atom_types_mapped", atom_types)
        self.register_buffer("element_indices", elem_indices)

        res_counts = torch.bincount(res_indices, minlength=self.num_residues).clamp_min(1).float()
        self.register_buffer("residue_counts", res_counts)

        adj: List[List[int]] = [[] for _ in range(n)]
        bond_pairs_list: List[Tuple[int, int]] = []
        seen_bonds = set()
        if hasattr(topology, "bonds") and topology.bonds:
            for b in topology.bonds:
                i, j = int(b.atom1.index), int(b.atom2.index)
                if i == j:
                    continue
                key = (min(i, j), max(i, j))
                if key not in seen_bonds:
                    seen_bonds.add(key)
                    bond_pairs_list.append(key)
                    adj[i].append(j)
                    adj[j].append(i)
        for lst in adj:
            lst.sort()

        if bond_pairs_list:
            bond_pairs = torch.tensor(bond_pairs_list, dtype=torch.long).t().contiguous()
        else:
            bond_pairs = torch.empty((2, 0), dtype=torch.long)
        self.register_buffer("bond_pairs", bond_pairs)

        angle_pairs_list: List[Tuple[int, int]] = []
        seen_angles = set()
        adj_13: List[List[int]] = [[] for _ in range(n)]
        for center in range(n):
            nbrs = adj[center]
            for idx_a in range(len(nbrs)):
                for idx_b in range(idx_a + 1, len(nbrs)):
                    a, c = nbrs[idx_a], nbrs[idx_b]
                    key = (min(a, c), max(a, c))
                    if key not in seen_bonds and key not in seen_angles:
                        seen_angles.add(key)
                        angle_pairs_list.append(key)
                        adj_13[a].append(c)
                        adj_13[c].append(a)
        if angle_pairs_list:
            angle_pairs = torch.tensor(angle_pairs_list, dtype=torch.long).t().contiguous()
        else:
            angle_pairs = torch.empty((2, 0), dtype=torch.long)
        self.register_buffer("angle_pairs", angle_pairs)

        max_fixed = 0
        fixed_lists: List[List[Tuple[int, int]]] = []
        for i in range(n):
            entries: List[Tuple[int, int]] = []
            for j in adj[i]:
                entries.append((j, 1))
            for j in adj_13[i][:6]:
                entries.append((j, 2))
            fixed_lists.append(entries)
            if len(entries) > max_fixed:
                max_fixed = len(entries)

        if max_fixed > 0:
            fixed_idx = torch.zeros((n, max_fixed), dtype=torch.long)
            fixed_mask = torch.zeros((n, max_fixed), dtype=torch.bool)
            fixed_etype = torch.zeros((n, max_fixed), dtype=torch.long)
            for i, entries in enumerate(fixed_lists):
                for slot, (j, et) in enumerate(entries):
                    fixed_idx[i, slot] = j
                    fixed_mask[i, slot] = True
                    fixed_etype[i, slot] = et
        else:
            fixed_idx = torch.empty((n, 0), dtype=torch.long)
            fixed_mask = torch.empty((n, 0), dtype=torch.bool)
            fixed_etype = torch.empty((n, 0), dtype=torch.long)

        self.register_buffer("fixed_nbr_idx", fixed_idx)
        self.register_buffer("fixed_nbr_mask", fixed_mask)
        self.register_buffer("fixed_nbr_etype", fixed_etype)

        chiral_triples = torch.zeros((n, 2), dtype=torch.long)
        has_chiral = torch.zeros(n, dtype=torch.bool)
        for i in range(n):
            cands = adj[i] if len(adj[i]) >= 2 else (adj[i] + adj_13[i])
            if len(cands) >= 2:
                chiral_triples[i, 0] = cands[0]
                chiral_triples[i, 1] = cands[1]
                has_chiral[i] = True
        self.register_buffer("chiral_triples", chiral_triples)
        self.register_buffer("has_chiral", has_chiral)

    def _pool_to_residues(self, tensor: torch.Tensor) -> torch.Tensor:
        b_size, _, channels = tensor.shape
        out = torch.zeros(
            (b_size, self.num_residues, channels),
            device=tensor.device,
            dtype=tensor.dtype,
        )
        idx = self.residue_indices.view(1, -1, 1).expand(b_size, -1, channels)
        out.scatter_add_(1, idx, tensor)
        return out / self.residue_counts.view(1, -1, 1).to(tensor.dtype)

    def forward(self, x_noisy: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        b_size, n_atoms, _ = x_noisy.shape
        assert n_atoms == self.num_atoms, f"Input N ({n_atoms}) != model num_atoms ({self.num_atoms})"

        x_in = x_noisy - x_noisy.mean(dim=1, keepdim=True)
        x = x_in

        h_static = (
            self.residue_idx_emb(self.residue_indices)
            + self.residue_type_emb(self.residue_types)
            + self.atom_type_emb(self.atom_types_mapped)
            + self.element_emb(self.element_indices)
        ).unsqueeze(0).expand(b_size, -1, -1)

        if self.se3_equivariant:
            h = self.init_norm(h_static).contiguous()
        else:
            h = self.init_norm(h_static + self.coord_encoder(x)).contiguous()

        t_emb = self.time_mlp(self.time_sinusoid(t).to(h.dtype))

        spatial_idx = batched_knn_indices(x, self.k_neighbors)
        spatial_mask = torch.ones_like(spatial_idx, dtype=torch.bool)
        spatial_etype = torch.zeros_like(spatial_idx, dtype=torch.long)

        if self.fixed_nbr_idx.shape[1] > 0:
            fixed_idx = self.fixed_nbr_idx.unsqueeze(0).expand(b_size, -1, -1)
            fixed_mask = self.fixed_nbr_mask.unsqueeze(0).expand(b_size, -1, -1)
            fixed_etype = self.fixed_nbr_etype.unsqueeze(0).expand(b_size, -1, -1)
            nbr_idx = torch.cat([fixed_idx, spatial_idx], dim=2)
            nbr_mask = torch.cat([fixed_mask, spatial_mask], dim=2)
            nbr_etype = torch.cat([fixed_etype, spatial_etype], dim=2)
        else:
            nbr_idx = spatial_idx
            nbr_mask = spatial_mask
            nbr_etype = spatial_etype

        for layer_idx, block in enumerate(self.egnn_layers):
            x, h = block(
                x,
                h,
                t_emb,
                nbr_idx,
                nbr_mask,
                nbr_etype,
                self.chiral_triples,
                self.has_chiral,
            )

            if self.use_residue_attn and layer_idx == self.residue_insert_after:
                res_h = self._pool_to_residues(h)
                res_x = self._pool_to_residues(x.float()).to(h.dtype)
                res_dist = torch.cdist(res_x.float(), res_x.float()).unsqueeze(-1)
                rbf_pair = self.res_pair_rbf(res_dist).to(h.dtype)

                ar = torch.arange(self.num_residues, device=x.device)
                seq_diff = (ar.unsqueeze(1) - ar.unsqueeze(0)).clamp(
                    -self.seq_sep_max, self.seq_sep_max
                ) + self.seq_sep_max
                seq_pair = self.seq_sep_emb(seq_diff).unsqueeze(0).expand(b_size, -1, -1, -1)
                pair_feat = self.res_pair_proj(torch.cat([rbf_pair, seq_pair], dim=-1))

                res_proj = self.res_in_proj(res_h)
                for res_block in self.res_blocks:
                    res_proj = res_block(res_proj, t_emb, pair_feat)

                res_ctx = self.res_out_proj(res_proj)
                atom_ctx = torch.gather(
                    res_ctx,
                    1,
                    self.residue_indices.view(1, -1, 1).expand(b_size, -1, self.node_feature_dim),
                )
                h = self.res_merge_norm(h + atom_ctx)
                if self.se3_long_range:
                    x = self.long_range_mid(x, h, self._pool_to_residues(x.float()).to(x.dtype),
                                            self._pool_to_residues(h), t_emb)

                if self.se3_equivariant and layer_idx + 1 < self.num_egnn_layers:
                    spatial_idx = batched_knn_indices(x, self.k_neighbors)
                    if self.fixed_nbr_idx.shape[1] > 0:
                        nbr_idx = torch.cat([fixed_idx, spatial_idx], dim=2)
                    else:
                        nbr_idx = spatial_idx

        if self.se3_long_range:
            x = self.long_range_out(x, h, self._pool_to_residues(x.float()).to(x.dtype),
                                    self._pool_to_residues(h), t_emb)
        if self.se3_equivariant:
            out = self.out_scale * (x - x_in)
        else:
            shift, scale = self.final_adaln(t_emb).chunk(2, dim=-1)
            h_final = self.final_norm(h) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
            out = self.final_head(h_final)

        out = out - out.mean(dim=1, keepdim=True)
        return out.float()
