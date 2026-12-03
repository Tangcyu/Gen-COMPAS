"""Enhanced training pipeline for Gen-COMPAS (``Generative.variant: enhanced``).

Separate from the original trainer (``common/diffusion_train.py``, which shares the
coordinate cache and torchrun launcher). Provides:
- Isotropic scalar coordinate normalization (eliminates per-axis 3D distortion).
- Zero-CoM v-prediction diffusion with true zero-terminal-SNR cosine schedule.
- Vector-Geometric Atom-GNN + Pair-Biased Residue Transformer (an
  SE(3)-equivariant EGNN mode is experimental).
- Min-SNR-gamma loss weighting + SNR-gated covalent-bond, 1-3 angle, local
  pairwise distance, and steric-clash losses.
- Exponential Moving Average (EMA) weights + held-out validation checkpointing.
- Native BF16 autocast on modern NVIDIA GPUs (Ampere/Hopper/Blackwell).
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta
import json
import math
import os
import random
import time
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.data.distributed import DistributedSampler
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from tqdm import tqdm
import yaml

from utils.coordinate_contract import (
    create_coordinate_contract,
    load_coordinate_contract,
    save_coordinate_contract,
)
from utils.data_loader import MMapProteinDataset, ProteinDataset
from utils.diffusion_v2 import EnhancedDiffusion, center_coords_v2
from utils.logger import get_logger
from utils.mdtraj_io import load as quiet_md_load
from utils.model_v2 import EnhancedDiffusionModel

logger = get_logger(__name__)


class IsotropicProteinDataset(Dataset):
    """RMSD-aligned biomolecular trajectory with strictly isotropic 3D normalization."""

    def __init__(
        self,
        topology_path: str,
        dcd_path: str,
        alignment_atomselect: str = "all",
    ) -> None:
        super().__init__()
        if not os.path.exists(topology_path):
            raise FileNotFoundError(f"Topology file not found: {topology_path}")
        if not os.path.exists(dcd_path):
            raise FileNotFoundError(f"DCD file not found: {dcd_path}")

        traj = quiet_md_load(dcd_path, top=topology_path)
        if traj is None or traj.n_frames == 0:
            raise ValueError(f"Could not load trajectory: {dcd_path}")

        alignment_atomselect = alignment_atomselect or "all"
        alignment_indices = traj.topology.select(alignment_atomselect)
        if len(alignment_indices) < 3:
            raise ValueError(
                "Diffusion RMSD alignment needs at least three atoms; "
                f"{alignment_atomselect!r} matched {len(alignment_indices)}."
            )
        traj.superpose(traj[0], frame=0, atom_indices=alignment_indices)

        self.num_atoms = int(traj.n_atoms)
        self.num_samples = int(traj.n_frames)
        self.topology = traj.topology

        raw_coords = torch.tensor(traj.xyz, dtype=torch.float32)  # [F, N, 3] in nm
        # Center each frame independently, record global reference CoM for unnormalization
        frame_means = raw_coords.mean(dim=1, keepdim=True)  # [F, 1, 3]
        global_mean = frame_means.mean(dim=0, keepdim=True)  # [1, 1, 3]
        centered = raw_coords - frame_means

        # One isotropic std for all axes keeps distance ratios, angles, and chirality.
        iso_std = float(centered.std().item()) + 1e-8
        self.iso_std_nm = iso_std
        self.coord_mean = global_mean.squeeze(0).squeeze(0)  # [3]
        self.coord_std = torch.full((3,), iso_std, dtype=torch.float32)  # [3]
        self.coords = centered / iso_std
        self.reference_frame_nm = centered[0].clone()  # [N, 3] centered nm

        # Record empirical equilibrium covalent bond lengths (nm) for sampling diagnostics
        bonds = []
        if hasattr(self.topology, "bonds") and self.topology.bonds:
            seen = set()
            for b in self.topology.bonds:
                i, j = int(b.atom1.index), int(b.atom2.index)
                if i != j:
                    key = (min(i, j), max(i, j))
                    if key not in seen:
                        seen.add(key)
                        bonds.append(key)
        if bonds:
            bond_idx = torch.tensor(bonds, dtype=torch.long)  # [E, 2]
            d_bonds = torch.linalg.norm(
                centered[:, bond_idx[:, 0], :] - centered[:, bond_idx[:, 1], :], dim=-1
            )
            self.eq_bond_pairs = bond_idx
            self.eq_bond_lengths_nm = d_bonds.mean(dim=0)  # [E]
        else:
            self.eq_bond_pairs = torch.empty((0, 2), dtype=torch.long)
            self.eq_bond_lengths_nm = torch.empty((0,), dtype=torch.float32)

        logger.info(
            "Loaded isotropic dataset: %d frames, %d atoms, iso_std=%.4f nm (fit=%s).",
            self.num_samples,
            self.num_atoms,
            iso_std,
            alignment_atomselect,
        )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        return {"coords": self.coords[index]}

    def get_normalization_constants(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.coord_mean, self.coord_std


class ModelEMA:
    """Exponential Moving Average tracker for stable diffusion generation."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.ema_model = deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for ema_p, src_p in zip(self.ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(d).add_(src_p.data, alpha=1.0 - d)
        for ema_b, src_b in zip(self.ema_model.buffers(), model.buffers()):
            ema_b.copy_(src_b)


def _sample_random_so3_matrices(batch_size: int, device: torch.device) -> torch.Tensor:
    """Sample uniform random proper rotation matrices ``R in SO(3)`` (``det(R) = +1``)."""
    # Uniform unit quaternions -> exact Haar-measure SO(3) rotation matrices
    q = torch.randn((batch_size, 4), device=device, dtype=torch.float32)
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = q.unbind(dim=-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=1,
    )


def build_enhanced_model(
    model_cfg: Mapping[str, Any],
    enhanced_cfg: Mapping[str, Any],
    topology,
    device: torch.device,
) -> EnhancedDiffusionModel:
    """Instantiate ``EnhancedDiffusionModel`` from unified Generative config sections."""
    atom_names = [atom.name for atom in topology.atoms]
    num_egnn = int(
        enhanced_cfg.get("num_egnn_layers")
        or model_cfg.get("num_schnet_layers", 4)
    )
    k_nbr = int(enhanced_cfg.get("k_neighbors") or model_cfg.get("k_neighbors", 16))
    if bool(enhanced_cfg.get("se3_equivariant", False)):
        logger.warning(
            "Generative.enhanced.se3_equivariant is experimental and not yet validated; "
            "use the default frame-aligned mode for production runs."
        )
    return EnhancedDiffusionModel(
        num_atoms=topology.n_atoms,
        topology=topology,
        atom_types=atom_names,
        node_feature_dim=int(model_cfg.get("node_feature_dim", 64)),
        time_embedding_dim=int(model_cfg.get("time_embedding_dim", 128)),
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        num_egnn_layers=num_egnn,
        num_gat_layers=int(model_cfg.get("num_gat_layers", 2)),
        residue_attn_heads=int(model_cfg.get("residue_attn_heads", 4)),
        k_neighbors=k_nbr,
        num_rbf=int(enhanced_cfg.get("num_rbf", 32)),
        residue_ffn_mult=int(enhanced_cfg.get("residue_ffn_mult", 2)),
        dropout=float(enhanced_cfg.get("dropout", 0.05)),
        se3_equivariant=bool(enhanced_cfg.get("se3_equivariant", False)),
        se3_long_range=bool(enhanced_cfg.get("se3_long_range", False)),
    ).to(device)


def _setup_device(device_str: Optional[str]) -> torch.device:
    requested = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    if requested.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return requested


# ---------------------------------------------------------------------------
# Coordinate contract (shared with the original model, AutoNoise and RiteWeight)
# ---------------------------------------------------------------------------

def build_isotropic_contract(
    topology_path: str,
    dcd_path: str,
    alignment_atomselect: str = "all",
) -> Dict[str, Any]:
    """Create a coordinate contract whose normalization is one isotropic scale.

    The reference is the first frame, the fit atoms come from
    ``alignment_atomselect``, ``coord_mean`` is the mean per-frame centroid of
    the aligned trajectory and ``coord_std`` repeats the single standard
    deviation of per-frame-centered coordinates on all three axes. The
    contract format is the one written by the original trainer, so warm
    starts, AutoNoise and the RiteWeight diffusion export work unchanged.
    """
    traj = quiet_md_load(dcd_path, top=topology_path)
    if traj is None or traj.n_frames == 0:
        raise ValueError(f"Could not load trajectory: {dcd_path}")
    selected = traj.topology.select(alignment_atomselect or "all")
    if len(selected) < 3:
        raise ValueError(
            "Diffusion RMSD alignment needs at least three atoms; "
            f"{alignment_atomselect!r} matched {len(selected)}."
        )
    traj.superpose(traj[0], frame=0, atom_indices=selected)
    xyz = torch.as_tensor(traj.xyz, dtype=torch.float32)
    frame_means = xyz.mean(dim=1, keepdim=True)
    iso_std = float((xyz - frame_means).std().item()) + 1e-8
    return create_coordinate_contract(
        topology=traj.topology,
        reference_xyz=xyz[0].clone(),
        alignment_atom_indices=torch.as_tensor(selected, dtype=torch.long),
        coord_mean=frame_means.mean(dim=(0, 1)),
        coord_std=torch.full((3,), iso_std, dtype=torch.float32),
    )


def contract_iso_std(contract: Mapping[str, Any]) -> float:
    """Return the isotropic scale of an enhanced-model contract."""
    std = torch.as_tensor(contract["coord_std"], dtype=torch.float32).reshape(-1)
    if std.numel() != 3 or not torch.isfinite(std).all() or torch.any(std <= 0):
        raise ValueError("Coordinate-contract coord_std must hold three positive values.")
    if float((std.max() - std.min()) / std.mean()) > 1e-5:
        raise ValueError(
            "The enhanced diffusion model needs an isotropic coordinate contract; "
            "this contract has per-axis scales (it was written by the original "
            "model). Start the enhanced model without init_checkpoint_path or "
            "set Generative.coordinate_contract.source to an enhanced contract."
        )
    return float(std.mean())


def resolve_contract_source(config: Mapping[str, Any]) -> Optional[str]:
    """Explicit source, else the warm-start checkpoint's contract, else None."""
    contract_cfg = config.get("coordinate_contract", {}) or {}
    if not contract_cfg.get("enabled", True):
        raise ValueError(
            "Generative.variant: enhanced always writes a coordinate contract; "
            "remove coordinate_contract.enabled: false."
        )
    source = contract_cfg.get("source")
    init_ckpt = config.get("init_checkpoint_path")
    if not source and init_ckpt:
        source = os.path.join(
            os.path.dirname(str(init_ckpt)),
            contract_cfg.get("filename", "coordinate_contract.pt"),
        )
    return str(source) if source else None


def load_or_build_contract(config: Mapping[str, Any]) -> Dict[str, Any]:
    data_cfg = config["data"]
    source = resolve_contract_source(config)
    if source:
        contract = load_coordinate_contract(source)
        contract_iso_std(contract)
        return contract
    topology_path = data_cfg.get("topology_path") or data_cfg.get("psf_path")
    # Same precedence as the dataset, the torchrun launcher and the original trainer.
    contract_cfg = config.get("coordinate_contract", {}) or {}
    selection = contract_cfg.get("alignment_atomselect") or data_cfg.get("alignment_atomselect") or "all"
    return build_isotropic_contract(str(topology_path), str(data_cfg["dcd_path"]), str(selection))


def _equilibrium_bonds(dataset, iso_std: float, max_frames: int = 4096):
    """Mean covalent bond lengths (nm) over evenly spaced training frames."""
    bonds = sorted(
        {
            (min(int(b.atom1.index), int(b.atom2.index)), max(int(b.atom1.index), int(b.atom2.index)))
            for b in dataset.topology.bonds
            if int(b.atom1.index) != int(b.atom2.index)
        }
    )
    if not bonds:
        return torch.empty((0, 2), dtype=torch.long), torch.empty((0,), dtype=torch.float32)
    pairs = torch.tensor(bonds, dtype=torch.long)
    frames = np.unique(np.linspace(0, len(dataset) - 1, min(len(dataset), max_frames), dtype=int))
    total = torch.zeros(len(bonds), dtype=torch.float64)
    for start in range(0, len(frames), 512):
        coords = torch.stack([dataset[int(i)]["coords"] for i in frames[start:start + 512]])
        total += torch.linalg.norm(
            coords[:, pairs[:, 0]] - coords[:, pairs[:, 1]], dim=-1
        ).double().sum(0)
    return pairs, (total / len(frames) * iso_std).float()


def _save_atomic(obj, path: str) -> None:
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


class _CheckpointedModel(torch.nn.Module):
    """Activation checkpointing inside DDP without re-entering DDP's forward."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x, t):
        return grad_checkpoint(self.model, x, t, use_reentrant=False)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_diffusion_model_v2(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Train serially, or as one torchrun CUDA worker of a DDP job."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0")) if world_size > 1 else 0
    launched_with_torchrun = "LOCAL_RANK" in os.environ and "RANK" in os.environ
    initialized_here = False
    previous_disabled = logger.disabled
    try:
        if world_size > 1 or launched_with_torchrun:
            if not torch.cuda.is_available():
                raise RuntimeError("torchrun diffusion training requires CUDA.")
            local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            if world_size > 1 and not dist.is_initialized():
                dist.init_process_group(backend="nccl", timeout=timedelta(minutes=60))
                initialized_here = True
            if world_size > 1:
                rank, world_size = dist.get_rank(), dist.get_world_size()
            logger.disabled = previous_disabled or rank != 0
            logger.info("Enhanced DDP training: %d CUDA workers.", world_size)
        else:
            device = _setup_device(config.get("device"))
        return _train_v2(config, device, rank, world_size)
    finally:
        logger.disabled = previous_disabled
        if initialized_here:
            dist.destroy_process_group()


def _train_v2(config: Mapping[str, Any], device: torch.device, rank: int = 0, world_size: int = 1) -> Dict[str, Any]:
    start_time = time.time()
    distributed = world_size > 1
    is_primary = rank == 0
    seed = int(config.get("random_seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    save_dir = str(config["save_dir"])
    if is_primary:
        os.makedirs(save_dir, exist_ok=True)

    data_cfg = config["data"]
    model_cfg = config["model"]
    diffusion_cfg = config["diffusion"]
    training_cfg = config["training"]
    enhanced_cfg = config.get("enhanced", {}) or {}
    contract_cfg = config.get("coordinate_contract", {}) or {}

    epochs = int(training_cfg["epochs"])
    if epochs < 1:
        raise ValueError("Generative.training.epochs must be at least 1.")
    grad_clip_value = float(training_cfg.get("grad_clip", 1.0))
    save_interval = int(training_cfg.get("save_interval", 50))
    if save_interval < 1:
        raise ValueError("Generative.training.save_interval must be at least 1.")
    init_ckpt = config.get("init_checkpoint_path")

    topology_path = data_cfg.get("topology_path") or data_cfg.get("psf_path")
    if not topology_path:
        raise ValueError("Generative.data.topology_path is required.")
    if not data_cfg.get("dcd_path"):
        raise ValueError("Generative.data.dcd_path is required.")

    if is_primary:
        cfg_dump = os.path.join(save_dir, datetime.now().strftime("%Y%m%d_%H%M%S_config.yaml"))
        with open(cfg_dump, "w", encoding="utf-8") as fh:
            yaml.safe_dump(json.loads(json.dumps(dict(config), default=str)), fh, sort_keys=False)

    contract = load_or_build_contract(config)
    iso_std = contract_iso_std(contract)
    cache_dir = data_cfg.get("coordinate_cache_dir")
    if distributed and not cache_dir:
        raise ValueError(
            "Distributed enhanced training requires Generative.data.coordinate_cache_dir; "
            "launch it through tools/diffusion_torchrun.py."
        )
    dataset_kwargs: Dict[str, Any] = {}
    dataset_type = ProteinDataset
    if cache_dir:
        dataset_type = MMapProteinDataset
        dataset_kwargs["cache_dir"] = cache_dir
    dataset = dataset_type(
        topology_path=str(topology_path),
        dcd_path=str(data_cfg["dcd_path"]),
        # Same precedence as tools/diffusion_torchrun.py (part of the cache fingerprint).
        alignment_atomselect=contract_cfg.get("alignment_atomselect") or data_cfg.get("alignment_atomselect", "all"),
        coordinate_contract=contract,
        **dataset_kwargs,
    )
    if len(dataset) == 0:
        raise ValueError("The diffusion training trajectory contains no frames.")

    if is_primary:
        save_coordinate_contract(
            contract,
            os.path.join(save_dir, contract_cfg.get("filename", "coordinate_contract.pt")),
            os.path.join(save_dir, contract_cfg.get("reference_filename", "canonical_reference.pdb")),
            dataset.topology,
        )
        reference = torch.as_tensor(contract["reference_xyz"], dtype=torch.float32)
        _save_atomic(torch.as_tensor(contract["coord_mean"], dtype=torch.float32).reshape(3), os.path.join(save_dir, "coord_mean.pt"))
        _save_atomic(torch.as_tensor(contract["coord_std"], dtype=torch.float32).reshape(3), os.path.join(save_dir, "coord_std.pt"))
        _save_atomic(reference - reference.mean(dim=0, keepdim=True), os.path.join(save_dir, "reference_frame.pt"))
        pairs, lengths = _equilibrium_bonds(dataset, iso_std)
        _save_atomic({"bond_pairs": pairs, "bond_lengths_nm": lengths}, os.path.join(save_dir, "equilibrium_bonds.pt"))
        logger.info(
            "Enhanced dataset: %d frames, %d atoms, iso_std=%.4f nm (contract %s).",
            len(dataset), dataset.num_atoms, iso_std,
            "inherited" if resolve_contract_source(config) else "new",
        )

    # Train / validation split (off for tiny synthetic datasets < 20 frames)
    val_ratio = float(enhanced_cfg.get("val_ratio", 0.05))
    n_total = len(dataset)
    if 0.0 < val_ratio < 0.5 and n_total >= 20:
        perm = np.random.default_rng(seed).permutation(n_total).tolist()
        n_val = max(1, int(round(n_total * val_ratio)))
        train_ds: Dataset = Subset(dataset, perm[n_val:])
        val_ds: Optional[Dataset] = Subset(dataset, perm[:n_val])
    else:
        train_ds, val_ds = dataset, None

    batch_size = min(int(training_cfg["batch_size"]), len(train_ds))
    if batch_size < 1:
        raise ValueError("Generative.training.batch_size must be at least 1.")
    pin_mem = device.type == "cuda"
    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed, drop_last=False)
        if distributed else None
    )
    val_sampler = (
        DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
        if distributed and val_ds is not None else None
    )
    # No DataLoader fork after NCCL initialization; memory-mapped frames are cheap.
    num_workers = 0 if distributed else int(training_cfg.get("num_workers", 4))
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=train_sampler is None, sampler=train_sampler,
        pin_memory=pin_mem, num_workers=num_workers, drop_last=False,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False, sampler=val_sampler,
                   pin_memory=pin_mem, num_workers=0, drop_last=False)
        if val_ds is not None else None
    )
    if distributed:
        logger.info(
            "Distributed batches: %d per GPU, %d global, %d batches per rank per epoch.",
            batch_size, batch_size * world_size, len(train_loader),
        )

    raw_model = build_enhanced_model(model_cfg, enhanced_cfg, dataset.topology, device)
    if init_ckpt:
        state_dict = torch.load(init_ckpt, map_location=device, weights_only=True)
        raw_model.load_state_dict(state_dict)
        logger.info("Warm-started enhanced model from %s", init_ckpt)
    total_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    logger.info("EnhancedDiffusionModel parameters: %.2f M", total_params / 1e6)

    ema_decay = float(enhanced_cfg.get("ema_decay", 0.995))
    ema = ModelEMA(raw_model, decay=ema_decay) if ema_decay > 0.0 else None

    use_ckpt = bool(enhanced_cfg.get("use_grad_checkpoint", False))
    model: torch.nn.Module = raw_model
    if distributed:
        model = DistributedDataParallel(
            _CheckpointedModel(raw_model) if use_ckpt else raw_model,
            device_ids=[device.index], output_device=device.index,
            find_unused_parameters=bool(enhanced_cfg.get("ddp_find_unused_parameters", True)),
        )
        # Synchronized init; independent noise/dropout per rank.
        random.seed(seed + rank)
        np.random.seed(seed + rank)
        torch.manual_seed(seed + rank)
        torch.cuda.manual_seed_all(seed + rank)

    diffusion = EnhancedDiffusion(
        timesteps=int(diffusion_cfg["timesteps"]),
        beta_schedule=str(diffusion_cfg.get("beta_schedule", "cosine")),
        device=device,
        prediction_type=str(enhanced_cfg.get("prediction_type", "v")),
        zero_terminal_snr=bool(enhanced_cfg.get("zero_terminal_snr", True)),
        min_snr_gamma=float(enhanced_cfg.get("min_snr_gamma", 5.0)),
    )

    lr = float(training_cfg["lr"])
    weight_decay = float(training_cfg.get("weight_decay", 1e-6))
    adam_kwargs: Dict[str, Any] = {"lr": lr, "weight_decay": weight_decay}
    if device.type == "cuda":
        adam_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(model.parameters(), **adam_kwargs)
    except (TypeError, RuntimeError):
        adam_kwargs.pop("fused", None)
        optimizer = torch.optim.AdamW(model.parameters(), **adam_kwargs)

    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = max(1, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / max(1.0, float(total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    want_bf16 = bool(enhanced_cfg.get("use_bf16", True))
    use_cuda = device.type == "cuda"
    use_bf16 = use_cuda and want_bf16 and torch.cuda.is_bf16_supported()
    # use_bf16: false means full fp32. fp16 is used only as the fallback when bf16 was requested but the
    # GPU lacks it, or when Generative.enhanced.use_fp16 is set explicitly.
    use_fp16 = use_cuda and not use_bf16 and (want_bf16 or bool(enhanced_cfg.get("use_fp16", False)))
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    rot_aug = bool(enhanced_cfg.get("rotation_augmentation", False))
    bond_w = float(enhanced_cfg.get("bond_loss_weight", 2.0))
    local_w = float(enhanced_cfg.get("local_dist_loss_weight", 1.0))
    clash_w = float(enhanced_cfg.get("clash_loss_weight", 0.5))
    loss_kwargs = dict(
        bond_pairs=raw_model.bond_pairs, angle_pairs=raw_model.angle_pairs, coord_std_nm=iso_std,
        bond_loss_weight=bond_w, local_dist_loss_weight=local_w, clash_loss_weight=clash_w,
    )

    logger.info(
        "Training enhanced diffusion: epochs=%d, batch=%d/GPU x %d, amp=%s, rot_aug=%s, ema=%.4f, "
        "terminal_sqrt_alpha_bar=%.5f",
        epochs, batch_size, world_size,
        "bf16" if use_bf16 else ("fp16" if use_fp16 else "fp32"),
        rot_aug, ema_decay, float(diffusion.sqrt_alphas_cumprod[-1].item()),
    )

    best_score = float("inf")
    best_model_path = os.path.join(save_dir, "best_model.pt")
    history = []
    metric_keys = ("total", "diff", "bond", "local_dist", "clash")

    for epoch in range(epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        sums = torch.zeros(len(metric_keys) + 1, dtype=torch.float64, device=device)
        skipped = 0
        epoch_t0 = time.time()

        progress = tqdm(train_loader, desc=f"[Enhanced] Epoch {epoch + 1}/{epochs}", leave=False,
                        disable=not is_primary)
        for batch in progress:
            x0 = batch["coords"].to(device, non_blocking=pin_mem)
            x0, _ = center_coords_v2(x0)
            if rot_aug:
                rot = _sample_random_so3_matrices(x0.size(0), device)
                x0 = torch.bmm(x0, rot.transpose(1, 2))

            b = x0.size(0)
            strat = (torch.arange(b, device=device, dtype=torch.float32) + torch.rand(b, device=device)) / b
            t = torch.clamp((strat * diffusion.timesteps).long(), 0, diffusion.timesteps - 1)
            t = t[torch.randperm(b, device=device)]

            x_noisy, noise, _ = diffusion.add_noise(x0, t)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(use_bf16 or use_fp16), dtype=amp_dtype):
                if use_ckpt and not distributed:
                    model_out = grad_checkpoint(model, x_noisy, t, use_reentrant=False)
                else:
                    model_out = model(x_noisy, t)

            loss, metrics = diffusion.compute_training_loss(
                model_out.float(), x0.float(), x_noisy.float(), noise.float(), t, **loss_kwargs,
            )

            finite = torch.isfinite(loss).to(torch.int32)
            if distributed:
                # All ranks must skip together, or peers hang in the gradient all-reduce.
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                skipped += 1
                logger.warning("Non-finite loss at epoch %d - skipping batch on all ranks.", epoch + 1)
                continue

            if use_fp16:
                scaler.scale(loss).backward()
                if grad_clip_value > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_value)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_value)
                optimizer.step()

            scheduler.step()
            if ema is not None:
                ema.update(raw_model)

            sums += torch.tensor([metrics[k] * b for k in metric_keys] + [b], dtype=torch.float64, device=device)
            if is_primary:
                progress.set_postfix(loss=f"{metrics['total']:.4f}", bond=f"{metrics['bond']:.4f}",
                                     lr=f"{scheduler.get_last_lr()[0]:.2e}")

        if distributed:
            dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        if sums[-1].item() == 0:
            raise RuntimeError(f"Every batch produced a non-finite loss in epoch {epoch + 1}.")
        train_avg = {k: float(sums[i] / sums[-1]) for i, k in enumerate(metric_keys)}

        eval_model = ema.ema_model if ema is not None else raw_model
        val_loss: Optional[float] = None
        if val_loader is not None:
            eval_model.eval()
            vsum = torch.zeros(2, dtype=torch.float64, device=device)
            with torch.inference_mode():
                for vbatch in val_loader:
                    vx0 = vbatch["coords"].to(device, non_blocking=pin_mem)
                    vx0, _ = center_coords_v2(vx0)
                    vb = vx0.size(0)
                    vt = torch.linspace(0, diffusion.timesteps - 1, vb, device=device).long()
                    vx_noisy, vnoise, _ = diffusion.add_noise(vx0, vt)
                    with torch.amp.autocast("cuda", enabled=(use_bf16 or use_fp16), dtype=amp_dtype):
                        vout = eval_model(vx_noisy, vt)
                    vloss, _ = diffusion.compute_training_loss(
                        vout.float(), vx0.float(), vx_noisy.float(), vnoise.float(), vt, **loss_kwargs,
                    )
                    if torch.isfinite(vloss):
                        vsum += torch.tensor([float(vloss.item()) * vb, vb], dtype=torch.float64, device=device)
            if distributed:
                dist.all_reduce(vsum, op=dist.ReduceOp.SUM)
            if vsum[1].item() > 0:
                val_loss = float(vsum[0] / vsum[1])

        score = val_loss if val_loss is not None else train_avg["total"]
        record = {
            "epoch": epoch + 1,
            "train_loss": round(train_avg["total"], 6),
            "train_diff": round(train_avg["diff"], 6),
            "train_bond": round(train_avg["bond"], 6),
            "train_local_dist": round(train_avg["local_dist"], 6),
            "train_clash": round(train_avg["clash"], 6),
            "val_loss": None if val_loss is None else round(val_loss, 6),
            "lr": scheduler.get_last_lr()[0],
            "skipped_batches": skipped,
            "epoch_seconds": round(time.time() - epoch_t0, 2),
        }
        history.append(record)
        logger.info(
            "Epoch %d/%d | train=%.5f (diff=%.5f, bond=%.5f, local=%.5f, clash=%.5f) | val=%s | lr=%.2e | %.1fs",
            epoch + 1, epochs, train_avg["total"], train_avg["diff"], train_avg["bond"],
            train_avg["local_dist"], train_avg["clash"],
            "n/a" if val_loss is None else f"{val_loss:.5f}", scheduler.get_last_lr()[0],
            record["epoch_seconds"],
        )

        if score < best_score:
            best_score = score
            if is_primary:
                _save_atomic(eval_model.state_dict(), best_model_path)
        if is_primary and (epoch + 1) % save_interval == 0:
            _save_atomic(eval_model.state_dict(), os.path.join(save_dir, f"model_epoch_{epoch + 1}.pt"))

    final_model_path = os.path.join(save_dir, "final_model.pt")
    final_src = ema.ema_model if ema is not None else raw_model
    if is_primary:
        _save_atomic(final_src.state_dict(), final_model_path)
        meta = {
            "variant": "enhanced",
            "num_atoms": int(dataset.num_atoms),
            "num_residues": int(dataset.topology.n_residues),
            "iso_std_nm": iso_std,
            "prediction_type": diffusion.prediction_type,
            "timesteps": diffusion.timesteps,
            "world_size": world_size,
            "batch_size_per_gpu": batch_size,
            "best_score": round(best_score, 6),
            "wall_seconds": round(time.time() - start_time, 3),
            "epochs": epochs,
            "history": history,
        }
        with open(os.path.join(save_dir, "diffusion_v2_meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
    if distributed:
        dist.barrier()

    logger.info("Enhanced diffusion training completed in %.2f s (best_score=%.5f).",
                time.time() - start_time, best_score)
    return {
        "best_model": best_model_path,
        "final_model": final_model_path,
        "best_score": best_score,
        "wall_seconds": round(time.time() - start_time, 3),
    }


if __name__ == "__main__":
    import argparse

    from common.config import load_config

    parser = argparse.ArgumentParser(description="Train the enhanced (v2) diffusion model")
    parser.add_argument("--config", required=True, help="Resolved workflow YAML")
    args = parser.parse_args()
    train_diffusion_model_v2(load_config(args.config)["Generative"])
