import torch
from torch.utils.data import Dataset
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import mdtraj as md

from utils.coordinate_contract import topology_signature, validate_topology
from utils.mdtraj_io import load_dcd as quiet_md_load_dcd


class ProteinDataset(Dataset):
    def __init__(
        self,
        topology_path: str,
        dcd_path: str,
        alignment_atomselect: str = "all",
        *,
        coordinate_contract: dict = None,
    ):
        super().__init__()
        if not os.path.exists(topology_path):
            raise FileNotFoundError(f"Topology file not found: {topology_path}")
        if not os.path.exists(dcd_path):
            raise FileNotFoundError(f"DCD file not found: {dcd_path}")

        traj = quiet_md_load_dcd(dcd_path, top=topology_path)
        if traj is None or traj.n_frames == 0:
            raise ValueError(f"Could not load trajectory: {dcd_path}")

        if coordinate_contract is not None:
            validate_topology(
                traj.topology,
                coordinate_contract["topology"],
                context="diffusion training topology",
            )
            reference_xyz = torch.as_tensor(
                coordinate_contract["reference_xyz"], dtype=torch.float32
            )
            alignment_indices = torch.as_tensor(
                coordinate_contract["alignment_atom_indices"], dtype=torch.long
            )
        else:
            selected = traj.topology.select(alignment_atomselect or "all")
            if len(selected) < 3:
                raise ValueError(
                    "Diffusion coordinate alignment needs at least three atoms; "
                    f"{alignment_atomselect!r} matched {len(selected)}."
                )
            reference_xyz = torch.tensor(traj.xyz[0], dtype=torch.float32)
            alignment_indices = torch.tensor(selected, dtype=torch.long)

        if reference_xyz.shape != (traj.n_atoms, 3):
            raise ValueError(
                "Coordinate-contract reference shape does not match the training "
                f"trajectory: expected {(traj.n_atoms, 3)}, got "
                f"{tuple(reference_xyz.shape)}."
            )
        if (
            alignment_indices.ndim != 1
            or alignment_indices.numel() < 3
            or torch.any(alignment_indices < 0)
            or torch.any(alignment_indices >= traj.n_atoms)
        ):
            raise ValueError(
                "Coordinate-contract alignment indices must contain at least "
                "three valid atom indices."
            )
        reference = md.Trajectory(
            reference_xyz.numpy()[None, :, :], traj.topology
        )
        align = alignment_indices.numpy().astype(np.int64, copy=False)
        traj.superpose(reference, atom_indices=align, ref_atom_indices=align)

        self.num_atoms = traj.n_atoms
        self.num_samples = traj.n_frames
        self.topology = traj.topology
        self.reference_xyz = reference_xyz
        self.alignment_atom_indices = alignment_indices
        self.coords = torch.tensor(traj.xyz, dtype=torch.float32)

        # Normalize coordinates
        if coordinate_contract is None:
            self.coord_mean = self.coords.mean(dim=(0, 1), keepdim=True)
            self.coord_std = self.coords.std(dim=(0, 1), keepdim=True) + 1e-8
        else:
            self.coord_mean = torch.as_tensor(
                coordinate_contract["coord_mean"], dtype=torch.float32
            ).view(1, 1, 3)
            self.coord_std = torch.as_tensor(
                coordinate_contract["coord_std"], dtype=torch.float32
            ).view(1, 1, 3)
            if not torch.isfinite(self.coord_mean).all():
                raise ValueError("Coordinate-contract mean contains non-finite values.")
            if (
                not torch.isfinite(self.coord_std).all()
                or torch.any(self.coord_std <= 0)
            ):
                raise ValueError(
                    "Coordinate-contract standard deviation must be finite and positive."
                )
        self.coords = (self.coords - self.coord_mean) / self.coord_std
        print(
            f"Dataset loaded and RMSD-aligned to canonical reference: "
            f"{self.num_samples} frames, {self.num_atoms} atoms "
            f"({len(alignment_indices)} fit atoms from "
            f"{alignment_atomselect!r})."
        )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict:
        return {'coords': self.coords[index]}

    def get_normalization_constants(self) -> tuple:
        return self.coord_mean.squeeze(), self.coord_std.squeeze()

    def unnormalize(self, coords_norm: torch.Tensor) -> torch.Tensor:
        mean = self.coord_mean.to(coords_norm.device)
        std = self.coord_std.to(coords_norm.device)
        return coords_norm * std + mean


def _coordinate_cache_fingerprint(topology_path, dcd_path, coordinate_contract, alignment_atomselect):
    def file_identity(filename):
        path = Path(filename).expanduser().resolve()
        stat = path.stat()
        return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    def tensor_identity(value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().contiguous().numpy()
        if isinstance(value, np.ndarray):
            return {"dtype": str(value.dtype), "shape": list(value.shape),
                    "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
        raise TypeError(f"Unsupported coordinate-contract value: {type(value).__name__}")

    contract = json.dumps(coordinate_contract, sort_keys=True, default=tensor_identity)
    return {
        "version": 1,
        "topology": file_identity(topology_path),
        "trajectory": file_identity(dcd_path),
        "alignment_atomselect": alignment_atomselect or "all",
        "coordinate_contract_sha256": hashlib.sha256(contract.encode()).hexdigest(),
    }


def _open_coordinate_cache(cache_dir, fingerprint):
    metadata_path = cache_dir / "metadata.pt"
    metadata = torch.load(metadata_path, map_location="cpu", weights_only=True)
    if metadata.get("fingerprint") != fingerprint:
        raise ValueError("Coordinate cache is stale; run prepare_coordinate_cache again.")
    filename = metadata.get("coords_file", "")
    if not filename or Path(filename).name != filename:
        raise ValueError("Invalid coordinate-cache array filename.")
    coords = np.load(cache_dir / filename, mmap_mode="r", allow_pickle=False)
    shape = (metadata["num_samples"], metadata["num_atoms"], 3)
    if coords.dtype != np.float32 or coords.shape != shape or shape[0] < 1:
        raise ValueError("Coordinate-cache array shape or dtype does not match its metadata.")
    return metadata, coords


def prepare_coordinate_cache(
    topology_path, dcd_path, coordinate_contract=None, alignment_atomselect="all", *, cache_dir
):
    """Prepare one shared, normalized float32 array using the existing dataset.

    Call once per host before starting training ranks. An exclusive file lock
    also makes simultaneous preparation requests reuse the first completed
    cache. Metadata is published last and names an immutable array generation,
    so readers never combine old metadata with newly normalized coordinates.
    """
    cache_dir = Path(cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    with (cache_dir / ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fingerprint = _coordinate_cache_fingerprint(
            topology_path, dcd_path, coordinate_contract, alignment_atomselect
        )
        try:
            _open_coordinate_cache(cache_dir, fingerprint)
        except (OSError, ValueError, RuntimeError, EOFError, KeyError):
            pass
        else:
            return cache_dir

        dataset = ProteinDataset(
            topology_path, dcd_path, alignment_atomselect,
            coordinate_contract=coordinate_contract,
        )
        generation = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
        filename = f"coords-{generation}.npy"
        metadata = {
            "fingerprint": fingerprint, "coords_file": filename,
            "num_atoms": dataset.num_atoms, "num_samples": dataset.num_samples,
            "topology": topology_signature(dataset.topology),
            "reference_xyz": dataset.reference_xyz,
            "alignment_atom_indices": dataset.alignment_atom_indices,
            "coord_mean": dataset.coord_mean, "coord_std": dataset.coord_std,
        }
        temporary_paths = []
        try:
            with tempfile.NamedTemporaryFile(dir=cache_dir, prefix=".coords-", delete=False) as handle:
                temporary_coords = Path(handle.name)
                temporary_paths.append(temporary_coords)
                np.save(handle, dataset.coords.numpy(), allow_pickle=False)
                handle.flush()
                os.fsync(handle.fileno())
            if fingerprint != _coordinate_cache_fingerprint(
                topology_path, dcd_path, coordinate_contract, alignment_atomselect
            ):
                raise RuntimeError("Coordinate-cache inputs changed during preparation.")
            with tempfile.NamedTemporaryFile(dir=cache_dir, prefix=".metadata-", delete=False) as handle:
                temporary_metadata = Path(handle.name)
                temporary_paths.append(temporary_metadata)
                torch.save(metadata, handle)
                handle.flush()
                os.fsync(handle.fileno())
            temporary_coords.replace(cache_dir / filename)
            temporary_metadata.replace(cache_dir / "metadata.pt")
            # metadata.pt names one generation; drop the superseded copies so a
            # cache_dir reused across iterations does not grow without bound.
            # Processes that already mapped an old file keep reading it (POSIX).
            for stale in cache_dir.glob("coords-*.npy"):
                if stale.name != filename:
                    stale.unlink(missing_ok=True)
        finally:
            for path in temporary_paths:
                path.unlink(missing_ok=True)
    return cache_dir


class MMapProteinDataset(Dataset):
    """Read a prepared coordinate cache without allocating a full tensor copy."""

    def __init__(
        self, topology_path, dcd_path, alignment_atomselect="all", *,
        coordinate_contract=None, cache_dir,
    ):
        super().__init__()
        cache_dir = Path(cache_dir).expanduser().resolve()
        with (cache_dir / ".lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            fingerprint = _coordinate_cache_fingerprint(
                topology_path, dcd_path, coordinate_contract, alignment_atomselect
            )
            metadata, self.coords = _open_coordinate_cache(cache_dir, fingerprint)
            self._coords_path = str(cache_dir / metadata["coords_file"])
            self.topology = md.load_topology(str(topology_path))
            validate_topology(self.topology, metadata["topology"], context="coordinate cache")
        for name in ("num_atoms", "num_samples", "reference_xyz", "alignment_atom_indices",
                     "coord_mean", "coord_std"):
            setattr(self, name, metadata[name])

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        # A writable single-frame copy avoids exposing the read-only mapping to
        # PyTorch and keeps independent samples from modifying the shared cache.
        return {"coords": torch.from_numpy(np.array(self.coords[index], dtype=np.float32, copy=True))}

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("coords")
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.coords = np.load(self._coords_path, mmap_mode="r", allow_pickle=False)

    def get_normalization_constants(self):
        return self.coord_mean.squeeze(), self.coord_std.squeeze()

    def unnormalize(self, coords_norm):
        return coords_norm * self.coord_std.to(coords_norm.device) + self.coord_mean.to(coords_norm.device)
