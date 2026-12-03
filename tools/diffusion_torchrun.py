"""Prepare one shared coordinate cache, then torchrun the existing trainer.

Run with an iteration's resolved configuration, for example:
    python -m tools.diffusion_torchrun --config 1st.Iteration/effective_config.yaml

The ordinary workflow also invokes this launcher when
Generative.training.distributed.enabled is true. Batch size is per GPU; the
learning rate is unchanged. Each node trains one model using its visible GPUs.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


TRAINER_MODULES = {"original": "common.diffusion_train", "enhanced": "common.diffusion_v2_train"}


def torchrun_command(config_path, nproc_per_node, variant="enhanced"):
    """Use the torchrun entry point belonging to this Python/conda environment."""
    entry = Path(sys.executable).with_name("torchrun")
    prefix = [str(entry)] if entry.is_file() else [sys.executable, "-m", "torch.distributed.run"]
    return prefix + [
        "--standalone", "--nnodes=1", f"--nproc-per-node={nproc_per_node}",
        "--max-restarts=0", "--module", TRAINER_MODULES[variant],
        "--config", str(config_path),
    ]


def prepare_training_config(config, *, nproc_per_node=None, cache_dir=None):
    """Reuse ProteinDataset preprocessing once, before any CUDA rank is started."""
    import torch
    from common.config import write_effective_config
    from utils.coordinate_contract import load_coordinate_contract
    from utils.data_loader import prepare_coordinate_cache

    resolved = deepcopy(config)
    generative = resolved["Generative"]
    training = generative["training"]
    distributed = training.get("distributed", {})
    workers = nproc_per_node if nproc_per_node is not None else distributed.get("nproc_per_node")
    if workers is None:
        workers = torch.cuda.device_count()
    if isinstance(workers, bool) or int(workers) != workers or int(workers) < 1:
        raise ValueError("nproc_per_node must be a positive integer.")
    workers = int(workers)
    if workers > torch.cuda.device_count():
        raise ValueError(f"Requested {workers} workers but only {torch.cuda.device_count()} CUDA devices are visible.")
    directory = cache_dir or distributed.get("cache_dir")
    if not directory:
        raise ValueError("Set Generative.training.distributed.cache_dir to a host-local cache directory.")

    contract_cfg = generative.get("coordinate_contract", {})
    source = contract_cfg.get("source")
    if not source and generative.get("init_checkpoint_path"):
        source = str(Path(generative["init_checkpoint_path"]).parent / contract_cfg.get("filename", "coordinate_contract.pt"))
    from common.config import generative_variant_name
    variant = generative_variant_name(resolved)
    if variant == "enhanced":
        # The enhanced model always trains in an isotropic contract. A new one is
        # built once here, so the shared cache and every rank use the same frame.
        import mdtraj as md
        from common.diffusion_v2_train import load_or_build_contract
        from utils.coordinate_contract import save_coordinate_contract
        if not source:
            output = Path(generative["save_dir"])
            output.mkdir(parents=True, exist_ok=True)
            source = str(output / ".torchrun_coordinate_contract.pt")
            topology = md.load_topology(generative["data"].get("topology_path") or generative["data"].get("psf_path"))
            save_coordinate_contract(load_or_build_contract(generative), source,
                                     str(output / ".torchrun_canonical_reference.pdb"), topology)
            contract_cfg = generative.setdefault("coordinate_contract", {})
            contract_cfg["source"] = source
        contract = load_coordinate_contract(source)
    else:
        contract = load_coordinate_contract(source) if contract_cfg.get("enabled", True) else None
    data = generative["data"]
    selection = contract_cfg.get("alignment_atomselect") or data.get("alignment_atomselect", "all")
    print(f"Preparing shared coordinates once in {directory}; CUDA workers start after preparation.", flush=True)
    cache = prepare_coordinate_cache(
        topology_path=data.get("topology_path") or data.get("psf_path"),
        dcd_path=data["dcd_path"], coordinate_contract=contract,
        alignment_atomselect=selection, cache_dir=directory,
    )
    data["coordinate_cache_dir"] = str(cache)
    # No DataLoader fork after NCCL initialization. Each rank reads lightweight
    # frame slices from the same host-local memory-mapped coordinate file.
    training["num_workers"] = 0
    generative["device"] = "cuda:0"  # torchrun overrides this using LOCAL_RANK.
    training.setdefault("distributed", {}).update(
        enabled=True, nproc_per_node=workers, cache_dir=str(cache),
        batch_size_scope="per_gpu",
    )
    output = Path(generative["save_dir"])
    output.mkdir(parents=True, exist_ok=True)
    prepared_path = output / "torchrun_config.yaml"
    write_effective_config(resolved, prepared_path)
    print(
        f"Prepared {workers} CUDA workers; batch={training['batch_size']} per GPU, "
        f"global batch={int(training['batch_size']) * workers}, "
        f"epochs={training['epochs']}, learning rate={training['lr']}.", flush=True,
    )
    return resolved, prepared_path, workers


def run_distributed_training(config, *, nproc_per_node=None, cache_dir=None, prepare_only=False):
    """Run the existing training implementation and propagate any worker failure."""
    resolved, prepared_path, workers = prepare_training_config(
        config, nproc_per_node=nproc_per_node, cache_dir=cache_dir,
    )
    from common.config import generative_variant_name
    command = torchrun_command(prepared_path, workers, generative_variant_name(resolved))
    generative = resolved["Generative"]
    output = Path(generative["save_dir"])
    launch = {
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "command": command, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "workers": workers, "batch_per_gpu": generative["training"]["batch_size"],
        "global_batch": int(generative["training"]["batch_size"]) * workers,
        "epochs": generative["training"]["epochs"],
        "coordinate_cache_dir": generative["data"]["coordinate_cache_dir"],
        "pretrained_checkpoint": generative.get("init_checkpoint_path"),
    }
    (output / "torchrun_launch.json").write_text(json.dumps(launch, indent=2) + "\n")
    print("Command: " + shlex.join(command), flush=True)
    if prepare_only:
        return {"config": str(prepared_path), "command": command}
    env = os.environ.copy()
    module_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = module_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    subprocess.run(command, check=True, env=env)
    return {"best_model": str(output / "best_model.pt"), "final_model": str(output / "final_model.pt")}


def main(argv=None):
    from common.config import load_config
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Already resolved iteration configuration")
    parser.add_argument("--nproc-per-node", type=int, help="Override the configured number of visible GPUs")
    parser.add_argument("--cache-dir", help="Override the host-local normalized coordinate cache")
    parser.add_argument("--prepare-only", action="store_true", help="Prepare and print the torchrun command without starting workers")
    args = parser.parse_args(argv)
    return run_distributed_training(
        load_config(args.config), nproc_per_node=args.nproc_per_node,
        cache_dir=args.cache_dir, prepare_only=args.prepare_only,
    )


if __name__ == "__main__":
    main()
