import os
import sys
import yaml
import pandas as pd
import numpy as np
import glob
from tqdm import tqdm
import argparse

# Import scikit-learn/SciPy before PyTorch. Some conda installations otherwise
# bind an older system libstdc++ through PyTorch before SciPy is loaded.
from vcn.process_traj import preprocess_traj
import torch
import torch.nn as nn


# === Import modules from your project ===
from vcn.loss import loss_vcns_soft_endpoints
from vcn.main import CommittorDataset
from vcn.custom_dataloader import MyDataLoader
from vcn.train import train_model
from vcn.model import Encoder
from vcn.zmatrix import (
    get_internal_coordinates,
    get_pair_distances,
    get_minimal_internal_coordinates,
)
from tools.tensor_table import load_tensor_features, load_tensor_table
from common.feature_contract import feature_schema, validate_riteweight_vcn_featurization, zmatrix_banner
from utils.mdtraj_io import load as quiet_md_load

# =========================================================
# === Utility functions ===
# =========================================================

def load_yaml_config(file_path):
    """Load YAML configuration file safely."""
    try:
        with open(file_path, 'r') as file:
            config = yaml.safe_load(file)
        return config
    except FileNotFoundError:
        raise FileNotFoundError(f"Error: Config file not found at {file_path}")
    except yaml.YAMLError as exc:
        raise RuntimeError(f"Error reading YAML file: {exc}")


def setup_device(device_str):
    """Initialize the torch device."""
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    return device


def prepare_output_dir(out_dir):
    """Create output directory if missing."""
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


# =========================================================
# === Trajectory Loading ===
# =========================================================

def load_training_trajectories(
    path0, label, traj_fns, stride, trajectory_column="trajectory_id"
):
    """Load and concatenate RiteWeight Torch tables or legacy CSV tables."""
    if not traj_fns:
        raise ValueError("VCN.traj_fns must contain at least one training table.")
    if isinstance(traj_fns, str):
        traj_fns = [traj_fns]
    traj_fns = [fn if os.path.isabs(fn) else os.path.join(path0, fn) for fn in traj_fns]
    print(f"Found VCN training tables: {traj_fns}")

    tables = []
    next_trajectory_id = 0
    for filename in traj_fns:
        if filename.lower().endswith((".pt", ".pth")):
            table = load_tensor_table(filename)
        else:
            table = pd.read_csv(filename)
        if trajectory_column in table.columns:
            local_ids, unique_ids = pd.factorize(
                table[trajectory_column], sort=False
            )
            table[trajectory_column] = local_ids + next_trajectory_id
            next_trajectory_id += len(unique_ids)
        elif len(traj_fns) > 1:
            table[trajectory_column] = next_trajectory_id
            next_trajectory_id += 1
        tables.append(table)
    traj = tables[0] if len(tables) == 1 else pd.concat(tables, ignore_index=True)

    if stride is not None:
        traj = traj[::int(stride)]

    return traj


def load_embedded_features(path0, traj_fns, stride, config):
    """Return RiteWeight's precomputed VCN inputs as a DataFrame, or None to use the DCD.

    Used only when every table carries features made with this VCN featurization
    (``RiteWeight.outputs.vcn.vcn_features``).
    """
    if (config.get("use_all", False) or config.get("pair_distance", False)
            or not config.get("atomselect")):
        return None
    if isinstance(traj_fns, str):
        traj_fns = [traj_fns]
    paths = [fn if os.path.isabs(fn) else os.path.join(path0, fn) for fn in traj_fns or []]
    if not paths or not all(fn.lower().endswith((".pt", ".pth")) for fn in paths):
        return None

    schema = feature_schema(config.get("zmatrix_scheme"))
    blocks, labels = [], None
    for path in paths:
        block = load_tensor_features(path)
        if block is None:
            return None
        spec = block["spec"]
        if (spec.get("atomselect") != config.get("atomselect") or spec.get("schema") != schema
                or spec.get("atom_order") is not None or spec.get("max_atoms") is not None
                or (labels is not None and block["labels"] != labels)):
            print(f"[WARN] features embedded in {path} do not match VCN; recomputing from the DCD.")
            return None
        labels = block["labels"]
        blocks.append(block["values"])

    values = np.concatenate(blocks, axis=0)
    if stride is not None:
        values = values[::int(stride)]
    print(f"Using VCN features precomputed by RiteWeight ({values.shape[0]} frames, {values.shape[1]} features).")
    return pd.DataFrame(values, columns=labels)


def load_dcd_trajectories(path0, dcdfile, topfile, stride):
    """Load and concatenate DCD trajectories."""
    dcd_paths = []

    if isinstance(dcdfile, list):
        dcd_paths = [os.path.join(path0, fn) for fn in dcdfile]
    elif isinstance(dcdfile, str):
        if "*" in dcdfile or os.path.isdir(os.path.join(path0, dcdfile)):
            base_path = os.path.join(path0, dcdfile)
            dcd_paths = (
                glob.glob(os.path.join(base_path, "*.dcd"))
                if os.path.isdir(base_path)
                else glob.glob(base_path)
            )
        else:
            dcd_paths = [os.path.join(path0, dcdfile)]
    else:
        raise ValueError("dcdfile must be a string, list, or directory path.")

    if len(dcd_paths) == 0:
        raise FileNotFoundError("No DCD files found!")

    print(f"Found DCD files: {dcd_paths}")
    loaded_trajs = [
        quiet_md_load(
            dcd,
            stride=int(stride) if stride else 1,
            top=os.path.join(path0, topfile),
        )
        for dcd in sorted(dcd_paths)
    ]

    dcdtraj = loaded_trajs[0].join(loaded_trajs[1:]) if len(loaded_trajs) > 1 else loaded_trajs[0]
    print(f"Total frames loaded from DCD files: {dcdtraj.n_frames}")
    return dcdtraj


def convert_to_zmatrix(dcdtraj, atomselect, atomindex, topfile, path0, use_all, pair_distance, scheme=None):
    """Convert DCD trajectory to internal (Z-matrix) coordinates."""
    if atomselect is not None:
        atomindex = dcdtraj.topology.select(atomselect) + 1
        print(f"Selected atom indices: {atomindex}")
    elif not atomindex:
        raise ValueError("Either atomselect or atomindex must be provided.")

    print("Converting to Z-matrix...")
    if use_all:
        labels, values = get_internal_coordinates(dcdtraj, atomindex)
    elif pair_distance:
        labels, values = get_pair_distances(dcdtraj, atomindex)
    else:
        print(zmatrix_banner(scheme))
        labels, values = get_minimal_internal_coordinates(dcdtraj, atomindex, scheme=scheme)

    z_data = pd.DataFrame({label: value for label, value in zip(labels, values.T)})
    print("DCD trajectory converted to Z-matrix.")
    return z_data, labels


# =========================================================
# === Training pipeline ===
# =========================================================

def train_committor_model(config, riteweight_config=None):
    """Main training routine."""

    if riteweight_config is not None:
        validate_riteweight_vcn_featurization(config, riteweight_config)

    random_seed = int(config.get("random_seed", 42))
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)

    # --- Extract configuration values ---
    label = config.get("label", "default_label")
    extra_label = config.get("extra_label", None)
    path0 = config.get("sampling_path", config.get("Sampling_path", "./"))
    out_dir = prepare_output_dir(config.get("out_dir", "./output/"))
    device = setup_device(config.get("device", "cuda:0"))

    use_z_matrix = config.get("z_matrix", False)
    use_all = config.get("use_all", False)
    pair_distance = config.get("pair_distance", False)
    dcdfile = config.get("dcdfile", None)
    topfile = config.get("topfile", None)
    atomindex = config.get("atomindex", [])
    atomselect = config.get("atomselect", None)
    traj_fns = config.get("traj_fns", None)
    stride = config.get("stride", None)
    cvs = config.get("cvs", [])
    periodic = config.get("periodic", False)
    val_ratio = config.get("val_ratio", 0.1)
    time_shift = int(config.get("time_shift", 1))
    trajectory_column = config.get("trajectory_column", "trajectory_id")

    epochs = config.get("epochs", 500)
    patience = config.get("patience", 20)
    num_layers = config.get("num_layers", 1)
    num_nodes = config.get("num_nodes", 32)
    batch_size_factor = config.get("batch_size_factor", 1.0)
    k_scale = config.get("k", 1000.0)
    learning_rate = float(config.get("learning_rate", config.get("learing_rate", 1e-4)))

    # --- Load trajectories ---
    traj = load_training_trajectories(
        path0, label, traj_fns, stride, trajectory_column=trajectory_column
    )

    if periodic:
        cvs = ["s" + cv for cv in cvs] + ["c" + cv for cv in cvs]

    if use_z_matrix:
        z_data = load_embedded_features(path0, traj_fns, stride, config)
        if z_data is not None:
            labels = list(z_data.columns)
        else:
            dcdtraj = load_dcd_trajectories(path0, dcdfile, topfile, stride)
            z_data, labels = convert_to_zmatrix(dcdtraj, atomselect, atomindex, topfile, path0, use_all,
                                                pair_distance, scheme=config.get("zmatrix_scheme"))
        if len(traj) != len(z_data):
            raise ValueError(
                "VCN table/DCD frame mismatch after stride: "
                f"{len(traj)} table rows versus {len(z_data)} coordinate frames."
            )
        traj = traj.reset_index(drop=True).join(z_data)
        cvs = labels
        print(f"Z-matrix joined. Final dimension: {len(labels)}")

    # --- Prepare training and validation sets ---
    _, train_data, val_data = preprocess_traj(
        data=traj,
        val_ratio=val_ratio,
        time_shift=time_shift,
        trajectory_column=trajectory_column,
        random_seed=random_seed,
    )
    train_set = CommittorDataset(data=train_data, variables=cvs, device=device)
    val_set = CommittorDataset(data=val_data, variables=cvs, device=device)

    # --- Build model ---
    label_suffix = f"{label}{extra_label}_patience{patience}" if extra_label else f"{label}_patience{patience}"
    model_name = os.path.join(out_dir, label_suffix)

    model = Encoder(num_input_features=len(cvs))
    model.build([num_nodes for _ in range(num_layers)] + [1],
                [nn.ELU() for _ in range(num_layers)] + [nn.Identity()])
    model.to(device)

    # --- Train model ---
    best_model = train_model(
        model_to_train=model,
        output_prefix=model_name,
        train_set=train_set,
        val_set=val_set,
        loss_function=loss_vcns_soft_endpoints,
        epochs=epochs,
        patience=patience,
        batch_size_factor=batch_size_factor,
        dataloader=MyDataLoader,
        k_scale=k_scale,
        learning_rate=learning_rate,
    )

    # --- Save CPU copy ---
    best_model = torch.jit.load(os.path.join(out_dir, f"{label_suffix}_best_model.pt"))
    cpu_model_path = os.path.join(out_dir, f"{label_suffix}_cpu_best_model.pt")
    best_model.to("cpu").save(cpu_model_path)
    print(f"Saved CPU model at {cpu_model_path}")
    return cpu_model_path


# =========================================================
# === Main ===
# =========================================================

def main():
    parser = argparse.ArgumentParser(description="Train VCN model with config file")
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    args = parser.parse_args()

    config_path = args.config
    if not os.path.isfile(config_path):
        print(f"Error: Config file {config_path} does not exist.")
        sys.exit(1)
    from common.config import load_config
    config = load_config(config_path)
    train_committor_model(config["VCN"], config.get("RiteWeight"))


if __name__ == "__main__":
    main()
