# train.py
import os
import time
from datetime import datetime, timedelta
import random
import yaml
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.cuda.amp import GradScaler, autocast
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from tqdm import tqdm

# Project imports
from utils.data_loader import ProteinDataset
from utils.coordinate_contract import (
    create_coordinate_contract,
    load_coordinate_contract,
    save_coordinate_contract,
)
from utils.model import DiffusionModel
from utils.diffusion import Diffusion, center_coords
from utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------
# Configuration and setup utilities
# ---------------------------------------------------------

def load_config(config_path: str) -> dict:
    """Load a YAML configuration file."""
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Config file not found: {config_path}")
    except yaml.YAMLError as e:
        raise RuntimeError(f"Error parsing YAML config: {e}")


def setup_device(device_str: str) -> torch.device:
    """Set up the CUDA or CPU device."""
    requested = torch.device(device_str or "cpu")
    device = torch.device("cpu") if requested.type == "cuda" and not torch.cuda.is_available() else requested
    logger.info(f"Using device: {device}")
    return device


def setup_dataloader(
    data_cfg: dict,
    training_cfg: dict,
    coordinate_contract: dict = None,
    alignment_atomselect: str = None,
    *,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 42,
):
    """Initialize the dataset and data loader."""
    topology_path = data_cfg.get('topology_path') or data_cfg.get('psf_path')
    if not topology_path:
        raise ValueError("Generative.data.topology_path is required.")
    if not data_cfg.get('dcd_path'):
        raise ValueError("Generative.data.dcd_path is required.")
    configured_batch_size = int(training_cfg['batch_size'])
    if configured_batch_size < 1:
        raise ValueError("Generative.training.batch_size must be at least 1.")
    cache_dir = data_cfg.get('coordinate_cache_dir')
    if world_size > 1 and not cache_dir:
        raise ValueError(
            "Distributed diffusion training requires "
            "Generative.data.coordinate_cache_dir; prepare the shared coordinate "
            "cache before torchrun to avoid loading the full trajectory per rank."
        )
    dataset_type = ProteinDataset
    dataset_kwargs = {}
    if cache_dir:
        from utils.data_loader import MMapProteinDataset
        dataset_type = MMapProteinDataset
        dataset_kwargs['cache_dir'] = cache_dir
    dataset = dataset_type(
        topology_path=topology_path,
        dcd_path=data_cfg['dcd_path'],
        coordinate_contract=coordinate_contract,
        alignment_atomselect=alignment_atomselect or data_cfg.get('alignment_atomselect', 'all'),
        **dataset_kwargs,
    )
    if len(dataset) == 0:
        raise ValueError("The diffusion training trajectory contains no frames.")
    sampler = (
        DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=True,
            seed=seed, drop_last=False,
        )
        if world_size > 1 else None
    )
    # Forking data-loader workers after NCCL initialization can deadlock. Reading
    # one memory-mapped frame requires no expensive worker-side preprocessing.
    num_workers = 0 if world_size > 1 else training_cfg.get('num_workers', 4)
    loader = DataLoader(
        dataset,
        batch_size=min(configured_batch_size, len(dataset)),
        shuffle=sampler is None,
        sampler=sampler,
        pin_memory=torch.cuda.is_available(),
        num_workers=num_workers,
        drop_last=False
    )
    logger.info(f"Dataset: {len(dataset)} samples, {dataset.num_atoms} atoms per sample.")
    if world_size > 1:
        logger.info(
            "Distributed batches: %s per GPU, %s global, %s batches per rank per epoch.",
            loader.batch_size, loader.batch_size * world_size, len(loader),
        )
    return dataset, loader


def _load_warm_start_weights(model, init_ckpt: str, device: torch.device):
    """Load learned weights without replacing topology-derived model buffers."""
    loaded = torch.load(init_ckpt, map_location=device)
    state_dict = loaded.get("model_state_dict", loaded) if isinstance(loaded, dict) else loaded
    if not isinstance(state_dict, dict):
        raise ValueError(f"Checkpoint does not contain a model state dict: {init_ckpt}")
    topology_buffers = {
        "residue_indices",
        "atom_types_mapped",
        "base_edges",
        "atom_segment_indices",
        "residue_segment_indices",
    }
    state_dict = {
        key: value for key, value in state_dict.items() if key not in topology_buffers
    }
    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(
            "Warm-start checkpoint has unexpected model parameters: "
            + ", ".join(incompatible.unexpected_keys)
        )
    if incompatible.missing_keys:
        logger.info(
            "Warm start initialized new architecture parameters: %s",
            ", ".join(incompatible.missing_keys),
        )


def setup_model(model_cfg: dict, dataset, device: torch.device, init_ckpt: str = None):
    """Create and initialize the diffusion model."""
    model = DiffusionModel(
        num_atoms=dataset.num_atoms,
        topology=dataset.topology,
        atom_types=[atom.name for atom in dataset.topology.atoms],
        node_feature_dim=model_cfg['node_feature_dim'],
        time_embedding_dim=model_cfg['time_embedding_dim'],
        hidden_dim=model_cfg['hidden_dim'],
        num_schnet_layers=model_cfg['num_schnet_layers'],
        num_gat_layers=model_cfg['num_gat_layers'],
        residue_attn_heads=model_cfg['residue_attn_heads'],
        k_neighbors=model_cfg['k_neighbors'],
        num_segment_layers=model_cfg.get('num_segment_layers', 2),
        segment_distance_rbf=model_cfg.get('segment_distance_rbf', 16),
    ).to(device)

    if init_ckpt:
        _load_warm_start_weights(model, init_ckpt, device)
        logger.info(f"Loaded model weights from checkpoint: {init_ckpt}")

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {total_params / 1e6:.2f} M")

    return model


def setup_optimizer_scheduler(model, training_cfg, steps_per_epoch):
    """Set up the optimizer and learning rate scheduler."""
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg['lr']),
        weight_decay=float(training_cfg['weight_decay'])
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=float(training_cfg['lr']),
        epochs=training_cfg['epochs'],
        steps_per_epoch=steps_per_epoch,
        pct_start=0.1
    )
    return optimizer, scheduler


# ---------------------------------------------------------
# Training loop
# ---------------------------------------------------------

class _CheckpointedModel(nn.Module):
    """Checkpoint the network inside DDP, without re-entering DDP's forward."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, coordinates, timesteps):
        return grad_checkpoint(
            self.model, coordinates, timesteps, use_reentrant=False
        )


def _save_model_weights(model, path):
    """Keep sampling-compatible parameter names and replace checkpoints atomically."""
    temporary = path + '.tmp'
    torch.save(model.state_dict(), temporary)
    os.replace(temporary, path)


def train_diffusion_model(config: dict):
    """Train normally, or synchronize one model across torchrun CUDA workers."""
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0')) if world_size > 1 else 0
    launched_with_torchrun = 'LOCAL_RANK' in os.environ and 'RANK' in os.environ
    initialized_here = False
    previous_logger_disabled = logger.disabled
    try:
        if world_size > 1 or launched_with_torchrun:
            if not torch.cuda.is_available():
                raise RuntimeError("torchrun diffusion training requires CUDA.")
            local_rank = int(os.environ['LOCAL_RANK'])
            torch.cuda.set_device(local_rank)
            device = torch.device('cuda', local_rank)
            if world_size > 1 and not dist.is_initialized():
                dist.init_process_group(
                    backend='nccl', timeout=timedelta(minutes=60)
                )
                initialized_here = True
            if world_size > 1:
                rank, world_size = dist.get_rank(), dist.get_world_size()
            logger.disabled = previous_logger_disabled or rank != 0
            logger.info("Distributed training: %s CUDA workers, rank 0 on %s.", world_size, device)
        else:
            device = setup_device(config['device'])
        return _train_diffusion_model(config, device, rank, world_size)
    finally:
        logger.disabled = previous_logger_disabled
        if initialized_here:
            dist.destroy_process_group()


def _train_diffusion_model(config, device, rank=0, world_size=1):
    """Shared scientific training implementation for serial and DDP execution."""
    start_time = time.time()
    distributed = world_size > 1
    is_primary = rank == 0
    seed = int(config.get("random_seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Set up directories and devices
    save_dir = config['save_dir']
    if is_primary:
        os.makedirs(save_dir, exist_ok=True)

    data_cfg = config['data']
    model_cfg = config['model']
    diffusion_cfg = config['diffusion']
    training_cfg = config['training']
    if int(training_cfg['epochs']) < 1:
        raise ValueError("Generative.training.epochs must be at least 1.")

    grad_clip_value = training_cfg.get('grad_clip', 0.0)
    save_interval = int(training_cfg.get('save_interval', 50))
    if save_interval < 1:
        raise ValueError("Generative.training.save_interval must be at least 1.")
    init_ckpt = config.get('init_checkpoint_path', None)
    contract_cfg = config.get("coordinate_contract", {})
    contract_enabled = bool(contract_cfg.get("enabled", True))
    contract_source = contract_cfg.get("source")
    if init_ckpt and contract_enabled and not contract_source:
        contract_source = os.path.join(
            os.path.dirname(init_ckpt),
            contract_cfg.get("filename", "coordinate_contract.pt"),
        )
    coordinate_contract = (
        load_coordinate_contract(contract_source) if contract_enabled else None
    )

    # Save configuration for reproducibility
    if is_primary:
        config_path = os.path.join(save_dir, datetime.now().strftime('%Y%m%d_%H%M%S_config.yaml'))
        with open(config_path, 'w') as f:
            yaml.dump(config, f)
        logger.info(f"Configuration saved to {config_path}")

    # Prepare data and normalization constants
    dataset, loader = setup_dataloader(
        data_cfg,
        training_cfg,
        coordinate_contract=coordinate_contract,
        alignment_atomselect=contract_cfg.get("alignment_atomselect"),
        rank=rank,
        world_size=world_size,
        seed=seed,
    )
    coord_mean, coord_std = dataset.get_normalization_constants()
    if contract_enabled and coordinate_contract is None:
        coordinate_contract = create_coordinate_contract(
            topology=dataset.topology,
            reference_xyz=dataset.reference_xyz,
            alignment_atom_indices=dataset.alignment_atom_indices,
            coord_mean=coord_mean,
            coord_std=coord_std,
        )
    if is_primary and coordinate_contract is not None:
        save_coordinate_contract(
            coordinate_contract,
            os.path.join(
                save_dir,
                contract_cfg.get("filename", "coordinate_contract.pt"),
            ),
            os.path.join(
                save_dir,
                contract_cfg.get("reference_filename", "canonical_reference.pdb"),
            ),
            dataset.topology,
        )
        logger.info("Saved canonical coordinate contract and reference structure.")
    if is_primary:
        torch.save(coord_mean.cpu(), os.path.join(save_dir, 'coord_mean.pt'))
        torch.save(coord_std.cpu(), os.path.join(save_dir, 'coord_std.pt'))
        logger.info("Saved normalization constants (mean/std).")

    # Initialize model and diffusion process
    raw_model = setup_model(model_cfg, dataset, device, init_ckpt)
    model = raw_model
    if distributed:
        model = DistributedDataParallel(
            _CheckpointedModel(raw_model),
            device_ids=[device.index], output_device=device.index,
            # Single-chain systems bypass the segment interaction layers.
            find_unused_parameters=True,
        )
        # Model initialization is synchronized; diffusion noise and dropout must
        # be independent across ranks that see different trajectory frames.
        random.seed(seed + rank)
        np.random.seed(seed + rank)
        torch.manual_seed(seed + rank)
        torch.cuda.manual_seed_all(seed + rank)
    diffusion = Diffusion(
        timesteps=diffusion_cfg['timesteps'],
        beta_schedule=diffusion_cfg['beta_schedule'],
        device=device
    )

    optimizer, scheduler = setup_optimizer_scheduler(model, training_cfg, len(loader))

    # Enable mixed precision if CUDA is available
    use_amp = device.type == 'cuda'
    scaler = GradScaler(enabled=use_amp)
    logger.info(f"Using AMP (mixed precision): {use_amp}")

    logger.info("Starting training...")
    best_loss = float('inf')
    best_model_path = os.path.join(save_dir, 'best_model.pt')

    for epoch in range(training_cfg['epochs']):
        if distributed:
            loader.sampler.set_epoch(epoch)
        model.train()
        epoch_loss = 0.0
        completed_samples = 0
        progress = tqdm(
            loader, desc=f"Epoch {epoch+1}/{training_cfg['epochs']}",
            leave=True, disable=not is_primary,
        )

        for step, batch in enumerate(progress):
            x0_uncentered = batch['coords'].to(device)
            t = torch.randint(0, diffusion_cfg['timesteps'], (x0_uncentered.size(0),), device=device)

            x_noisy_centered, _, _ = diffusion.add_noise(x0_uncentered, t)
            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=use_amp):
                pred_x0_centered = (
                    model(x_noisy_centered, t) if distributed else
                    grad_checkpoint(model, x_noisy_centered, t, use_reentrant=False)
                )
                x0_centered, _ = center_coords(x0_uncentered)
                loss = F.mse_loss(pred_x0_centered, x0_centered)

            loss_is_finite = torch.isfinite(loss).to(dtype=torch.int32)
            if distributed:
                # All ranks take the same branch below.
                dist.all_reduce(loss_is_finite, op=dist.ReduceOp.MIN)
            if not loss_is_finite.item():
                if is_primary:
                    logger.warning(f"Non-finite loss at Epoch {epoch+1}, Step {step} — skipping.")
                if distributed:
                    # Every rank still runs backward so DDP's gradient reduction
                    # completes; the update is then discarded on all ranks.
                    scaler.scale(loss).backward()
                    optimizer.zero_grad(set_to_none=True)
                continue

            # Backpropagation and optimization
            scaler.scale(loss).backward()

            if grad_clip_value > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_value)

            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()

            sample_count = x0_uncentered.size(0)
            epoch_loss += loss.item() * sample_count
            completed_samples += sample_count
            if is_primary:
                progress.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.3e}")

        if distributed:
            totals = torch.tensor(
                [epoch_loss, completed_samples], dtype=torch.float64, device=device
            )
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            epoch_loss, completed_samples = totals.tolist()
        if completed_samples == 0:
            raise RuntimeError(f"Every batch produced a NaN loss in epoch {epoch + 1}.")
        avg_loss = epoch_loss / completed_samples
        logger.info(f"Epoch {epoch+1} | Avg Loss: {avg_loss:.5f} | LR: {scheduler.get_last_lr()[0]:.3e}")

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            if is_primary:
                _save_model_weights(raw_model, best_model_path)
                logger.info(f"New best model saved ({avg_loss:.5f})")

        # Periodic checkpoint saving
        if is_primary and (epoch + 1) % save_interval == 0:
            ckpt_path = os.path.join(save_dir, f"model_epoch_{epoch+1}.pt")
            _save_model_weights(raw_model, ckpt_path)
            logger.info(f"Saved checkpoint: {ckpt_path}")

    # Save final model
    final_model_path = os.path.join(save_dir, 'final_model.pt')
    if is_primary:
        _save_model_weights(raw_model, final_model_path)
    if distributed:
        dist.barrier()
    logger.info(f"Training completed. Final model saved to {final_model_path}")
    logger.info(f"Total training time: {(time.time() - start_time)/3600:.2f} hours")
    return {"best_model": best_model_path, "final_model": final_model_path}


# ---------------------------------------------------------
# Entry point
# ---------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train the diffusion model")
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    args = parser.parse_args()

    config = load_config(args.config)
    train_diffusion_model(config['Generative'])
