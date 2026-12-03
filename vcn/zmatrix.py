import mdtraj as md
import numpy as np
from itertools import combinations


def get_internal_coordinates(traj, selected_atoms):
    """
    Compute bond lengths, bond angles, and dihedral angles between the
    selected atoms, and return the corresponding labels and values.

    Parameters:
    - traj: mdtraj.Trajectory object containing the loaded trajectory.
    - selected_atoms: list of selected atom indices (for example [1, 2, 3, 4]).

    Returns:
    - labels: list of internal-coordinate labels
      (for example ["Bond_1-2", "Angle_1-2-3", "Dihedral_1-2-3-4"]).
    - values: numpy.ndarray containing internal-coordinate values with shape
      [n_frames, n_internals].
    """
    labels = []
    values = []
    selected_atoms = [i - 1 for i in selected_atoms]

    # Compute bond lengths in angstroms.
    bonds = list(combinations(selected_atoms, 2))
    if bonds:
        bond_labels = [f"Bond_{a+1}-{b+1}" for a, b in bonds]
        bond_values = md.compute_distances(traj, bonds) * 10  # nm -> A
        labels.extend(bond_labels)
        values.append(bond_values)

    # Compute bond angles in degrees.
    angles = list(combinations(selected_atoms, 3))
    if angles:
        angle_labels = [f"Angle_{a+1}-{b+1}-{c+1}" for a, b, c in angles]
        angle_values = np.degrees(md.compute_angles(traj, angles))  # rad -> deg
        labels.extend(angle_labels)
        values.append(angle_values)

    # Compute dihedral angles in degrees and wrap them to [-180, 180].
    dihedrals = list(combinations(selected_atoms, 4))
    if dihedrals:
        dihedral_labels = [f"Dihedral_{a+1}-{b+1}-{c+1}-{d+1}" for a, b, c, d in dihedrals]
        dihedral_values = np.degrees(md.compute_dihedrals(traj, dihedrals))  # rad -> deg
        dihedral_values = (dihedral_values + 180) % 360 - 180
        labels.extend(dihedral_labels)
        values.append(dihedral_values)

    # Combine the values into a single array before returning.
    if values:
        values = np.hstack(values)
    else:
        values = np.empty((traj.n_frames, 0))

    return labels, values


ZMATRIX_SCHEMES = ("sequential", "fixed_anchor")
DEFAULT_ZMATRIX_SCHEME = "sequential"
FEATURE_SCHEMAS = {
    "sequential": "riteweight.sequential_internal_nm_radian_sincos.v2",
    "fixed_anchor": "riteweight.fixed_anchor_internal_nm_radian.v1",
}


def zmatrix_scheme_name(scheme=None):
    """Resolve the internal-coordinate scheme (``sequential`` unless set explicitly)."""
    name = DEFAULT_ZMATRIX_SCHEME if scheme is None else str(scheme).strip().lower()
    if name not in ZMATRIX_SCHEMES:
        raise ValueError(f"Unknown Z-matrix scheme {scheme!r}; use one of {ZMATRIX_SCHEMES}.")
    return name


def sincos_column_pairs(n_atoms, scheme=None):
    """Column indices (sin, cos) of each dihedral pair in the minimal internal coordinates."""
    if zmatrix_scheme_name(scheme) != "sequential":
        return []
    first = (n_atoms - 1) + (n_atoms - 2)
    nd = n_atoms - 3
    return [(first + j, first + nd + j) for j in range(nd)]


def get_minimal_internal_coordinates(traj, selected_atoms, scheme=None):
    """
    Compute the canonical RiteWeight/VCN internal coordinates.

    ``scheme="sequential"`` (default): a chain Z-matrix along the selected atoms in
    index order. Atom i contributes the distance r(i-1, i), the angle (i-2, i-1, i)
    and the dihedral (i-3, i-2, i-1, i); every dihedral is given as its sine and
    cosine, so the features are continuous across +-pi. The reference atoms of each
    dihedral are its chain neighbours, so the anchors cannot become collinear the way
    the fixed-anchor scheme does (for CA chains the virtual bond angles stay far from
    0 and pi). Columns: N-1 distances (nm), N-2 angles (rad), N-3 sines, N-3 cosines
    (4N-9 features).

    ``scheme="fixed_anchor"`` (legacy, explicit only): every atom is placed relative
    to the first three atoms a0, a1, a2 with raw dihedrals in radians (3N-6 features).
    It has +-pi wraps and, when an atom becomes collinear with the anchors, undefined
    dihedrals that flip by ~pi between consecutive frames.

    Parameters:
    - traj: mdtraj.Trajectory
    - selected_atoms: list of 1-based atom indices (e.g., [1, 2, 3, 4])
    - scheme: "sequential" (default) or "fixed_anchor"

    Returns:
    - labels: list of coordinate labels
    - values: np.ndarray of shape (n_frames, n_features)
    """
    scheme = zmatrix_scheme_name(scheme)
    selected_atoms = [i - 1 for i in selected_atoms]  # convert to 0-based
    num_atoms = len(selected_atoms)

    if num_atoms < 4:
        raise ValueError("Must select at least 4 atoms for RiteWeight features.")

    if scheme == "fixed_anchor":
        return _fixed_anchor_internal_coordinates(traj, selected_atoms)

    a = selected_atoms
    distances = [(a[i - 1], a[i]) for i in range(1, num_atoms)]
    angles = [(a[i - 2], a[i - 1], a[i]) for i in range(2, num_atoms)]
    dihedrals = [(a[i - 3], a[i - 2], a[i - 1], a[i]) for i in range(3, num_atoms)]

    distance_values = md.compute_distances(traj, distances)
    angle_values = md.compute_angles(traj, angles)
    dihedral_values = md.compute_dihedrals(traj, dihedrals)

    near = np.minimum(angle_values, np.pi - angle_values) < 0.2
    if near.size and near.any(axis=1).mean() > 0.01:
        worst = int(np.argmax(near.mean(axis=0)))
        i, j, k = (x + 1 for x in angles[worst])
        print(
            f"[WARN] sequential Z-matrix: {near.any(axis=1).mean():.1%} of frames have a chain angle "
            f"within 0.2 rad of 0 or pi (worst Angle_{i}-{j}-{k}: {near[:, worst].mean():.1%}); the "
            "adjacent dihedrals are ill-defined there. Prefer an atom selection forming a non-linear "
            "chain (e.g. 'name CA')."
        )

    labels = [f"Distance_{p+1}-{q+1}" for p, q in distances]
    labels += [f"Angle_{p+1}-{q+1}-{r+1}" for p, q, r in angles]
    labels += [f"SinDihedral_{p+1}-{q+1}-{r+1}-{t+1}" for p, q, r, t in dihedrals]
    labels += [f"CosDihedral_{p+1}-{q+1}-{r+1}-{t+1}" for p, q, r, t in dihedrals]
    values = np.concatenate(
        [distance_values, angle_values, np.sin(dihedral_values), np.cos(dihedral_values)], axis=1
    )
    expected = 4 * num_atoms - 9
    if values.shape[1] != expected:
        raise ValueError(f"Expected {expected} features but got {values.shape[1]}.")
    return labels, values


def _fixed_anchor_internal_coordinates(traj, selected_atoms):
    """Legacy fixed-anchor internal coordinates (0-based atom indices), 3N-6 features."""
    num_atoms = len(selected_atoms)
    a0, a1, a2 = selected_atoms[:3]
    later_atoms = selected_atoms[3:]

    distances = [(a0, a1), (a0, a2)] + [(a0, atom) for atom in later_atoms]
    angles = [(a1, a0, a2)] + [(a1, a0, atom) for atom in later_atoms]
    dihedrals = [(a2, a1, a0, atom) for atom in later_atoms]

    distance_values = md.compute_distances(traj, distances)
    angle_values = md.compute_angles(traj, angles)
    dihedral_values = md.compute_dihedrals(traj, dihedrals)

    labels = [
        f"Distance_{a0+1}-{a1+1}",
        f"Distance_{a0+1}-{a2+1}",
        f"Angle_{a1+1}-{a0+1}-{a2+1}",
    ]
    labels.extend(f"Distance_{a0+1}-{atom+1}" for atom in later_atoms)
    labels.extend(f"Angle_{a1+1}-{a0+1}-{atom+1}" for atom in later_atoms)
    labels.extend(
        f"Dihedral_{a2+1}-{a1+1}-{a0+1}-{atom+1}" for atom in later_atoms
    )

    values = np.concatenate(
        [
            distance_values[:, [0]],
            distance_values[:, [1]],
            angle_values[:, [0]],
            distance_values[:, 2:],
            angle_values[:, 1:],
            dihedral_values,
        ],
        axis=1,
    )

    dof_expected = 3 * num_atoms - 6
    if values.shape[1] != dof_expected:
        raise ValueError(f"Expected {dof_expected} features but got {values.shape[1]}.")

    return labels, values



def get_pair_distances(traj, selected_atoms):
    """
    Compute all pairwise distances between the selected atoms.

    Parameters:
    - traj: mdtraj.Trajectory
    - selected_atoms: list of 1-based atom indices (e.g., [1, 2, 3, 4])

    Returns:
    - labels: list of pair-distance labels
    - values: np.ndarray of shape (n_frames, n_pairs)
    """
    labels = []
    values = []
    selected_atoms = [i - 1 for i in selected_atoms]  # convert to 0-based
    num_atoms = len(selected_atoms)

    if num_atoms < 2:
        raise ValueError("Must select at least 2 atoms to compute internal coordinates.")

    # Compute pairwise distances in angstroms.
    bonds = list(combinations(selected_atoms, 2))
    if bonds:
        bond_labels = [f"Bond_{a+1}-{b+1}" for a, b in bonds]
        bond_values = md.compute_distances(traj, bonds) * 10  # nm -> A
        labels.extend(bond_labels)
        values.append(bond_values)

    # Combine into a single array.
    values = np.hstack(values) if values else np.empty((traj.n_frames, 0))
    return labels, values


def get_internal_bins(labels, values, bins=10):
    num_dimensions = values.shape[1]  # Number of internal-coordinate dimensions.
    if num_dimensions == 0:
        return labels, values, np.empty((0, bins))

    # Compute the discretization centers for each dimension using vectorized operations.
    min_vals = np.min(values, axis=0)  # [N]
    max_vals = np.max(values, axis=0)  # [N]

    bin_edges = np.linspace(min_vals[:, None], max_vals[:, None], bins + 1, axis=1)  # shape [N, bins+1]
    bin_centers = (bin_edges[:, :-1] + bin_edges[:, 1:]) / 2  # shape [N, bins]

    # Build the N-dimensional grid from the per-dimension bin centers.
    meshgrid = np.meshgrid(*bin_centers, indexing="ij")
    discrete_grid = np.column_stack([grid.ravel() for grid in meshgrid])
    return discrete_grid

# # # # Example usage
# from sys import argv
# dcdtraj = md.load(argv[1], top=argv[2])

# # # Define the selected atom indices
# selected_atoms = [1, 2, 3, 5, 9, 13, 14, 15, 17, 19]

# labels, values = get_internal_coordinates(dcdtraj, selected_atoms)

# print("Labels:", labels)
# print("Values:", values)
# print("Values shape:", values[0])

# import pandas as pd

# traj = pd.read_csv("../2D-RMSD-5ns-k-1.csv.gz")[:10000]
# data = pd.DataFrame({label: value for label, value in zip(labels, values.T)})
# traj_2 = traj.join(data)
