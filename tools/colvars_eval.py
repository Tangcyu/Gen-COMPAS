"""Pure-Python Colvars parser, CV evaluator, and OpenMM trajectory reporter.

Supports parsing NAMD ``colvars.in`` files as well as declarative YAML CV
definitions and writes exact NAMD ``.colvars.traj`` files consumed by
``tools/riteweight.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import warnings

import numpy as np

from tools.namd_parser import parse_pdb_atoms, resolve_namd_asset_path


@dataclass(frozen=True)
class TopologyAtomInfo:
    """Minimal per-atom metadata needed for Colvars group resolution and COMs."""

    index: int
    name: str
    resname: str
    resseq: int
    segid: str
    mass: float


@dataclass
class CVComponent:
    """Single collective-variable component inside a colvar."""

    kind: str  # distance, distanceZ, angle, dihedral, rmsd, gyration, coordNum
    groups: List[np.ndarray]  # list of 0-based atom index arrays
    coeff: float = 1.0
    exp: float = 1.0
    force_no_pbc: bool = False
    ref_positions_A: Optional[np.ndarray] = None  # shape (K, 3) in Angstroms for rmsd
    axis: Optional[np.ndarray] = None  # unit vector (3,) for distanceZ
    cutoff_A: float = 4.0  # for coordNum (Colvars default)
    exp_numer: int = 6
    exp_denom: int = 12


@dataclass
class ColvarDefinition:
    """Named collective variable composed of one or more additive components."""

    name: str
    components: List[CVComponent] = field(default_factory=list)


@dataclass
class ColvarsSpec:
    """Collection of collective variables and output frequency."""

    traj_frequency: int = 100
    colvars: List[ColvarDefinition] = field(default_factory=list)


# =========================================================
# === Topology helpers ===
# =========================================================


def topology_atoms_from_openmm(
    topology: Any,
    system: Any = None,
    psf_path: Optional[str | Path] = None,
) -> List[TopologyAtomInfo]:
    """Extract per-atom names, residue numbers, segment IDs, and masses."""
    masses: Optional[List[float]] = None
    if system is not None:
        import openmm.unit as unit

        masses = [
            float(system.getParticleMass(i).value_in_unit(unit.dalton))
            for i in range(system.getNumParticles())
        ]

    # OpenMM Topology chains store chain.id which for CharmmPsfFile is the PSF segid,
    # whereas PDB/PRMTOP may use chain IDs. If a PSF file is available, prefer PSF segids.
    psf_segids: Optional[List[str]] = None
    if psf_path is not None and Path(psf_path).is_file():
        psf_segids = _read_psf_segids(Path(psf_path))

    atoms: List[TopologyAtomInfo] = []
    for atom in topology.atoms():
        idx = atom.index
        res = atom.residue
        try:
            resseq = int(res.id)
        except (TypeError, ValueError):
            resseq = res.index + 1
        if psf_segids is not None and idx < len(psf_segids):
            segid = psf_segids[idx]
        else:
            segid = str(getattr(res.chain, "id", "") or "").strip()
        if masses is not None and idx < len(masses):
            mass = masses[idx]
        elif atom.element is not None:
            import openmm.unit as unit

            mass = float(atom.element.mass.value_in_unit(unit.dalton))
        else:
            mass = 12.0
        atoms.append(
            TopologyAtomInfo(
                index=idx,
                name=str(atom.name).strip(),
                resname=str(res.name).strip(),
                resseq=resseq,
                segid=segid,
                mass=mass if mass > 0.0 else 1.0,
            )
        )
    return atoms


def topology_atoms_from_mdtraj(top: Any, psf_path: Optional[str | Path] = None) -> List[TopologyAtomInfo]:
    """Extract per-atom info from an MDTraj Topology."""
    psf_segids = _read_psf_segids(Path(psf_path)) if psf_path and Path(psf_path).is_file() else None
    atoms: List[TopologyAtomInfo] = []
    for atom in top.atoms:
        res = atom.residue
        resseq = int(getattr(res, "resSeq", res.index + 1))
        if psf_segids is not None and atom.index < len(psf_segids):
            segid = psf_segids[atom.index]
        else:
            segid = str(getattr(res, "segment_id", "") or "").strip()
        mass = float(atom.element.mass) if atom.element is not None else 12.0
        atoms.append(
            TopologyAtomInfo(
                index=atom.index,
                name=str(atom.name).strip(),
                resname=str(res.name).strip(),
                resseq=resseq,
                segid=segid,
                mass=mass if mass > 0.0 else 1.0,
            )
        )
    return atoms


def _read_psf_segids(psf_path: Path) -> List[str]:
    """Read per-atom segment IDs from a CHARMM/NAMD PSF ``!NATOM`` block."""
    segids: List[str] = []
    in_atoms = False
    expected = 0
    with psf_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if "!NATOM" in line:
                parts = line.split()
                if parts:
                    expected = int(parts[0])
                in_atoms = True
                continue
            if in_atoms:
                s = line.strip()
                if not s:
                    continue
                parts = s.split()
                if len(parts) >= 2:
                    segids.append(parts[1])
                if len(segids) >= expected:
                    break
    return segids


# =========================================================
# === NAMD colvars.in Tokenizer & Recursive Block Parser ===
# =========================================================


def _tokenize_colvars(text: str) -> List[str]:
    """Tokenize a NAMD ``colvars.in`` file into words, ``{``, ``}``, and ``\\n``."""
    tokens: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if ch.isspace():
                i += 1
            elif ch in ("{", "}"):
                tokens.append(ch)
                i += 1
            elif ch in ('"', "'"):
                quote = ch
                i += 1
                start = i
                while i < n and line[i] != quote:
                    i += 1
                tokens.append(line[start:i])
                if i < n:
                    i += 1
            else:
                start = i
                while i < n and not line[i].isspace() and line[i] not in ("{", "}"):
                    i += 1
                tokens.append(line[start:i])
        tokens.append("\n")
    return tokens


def _parse_block(tokens: Sequence[str], pos: int) -> Tuple[List[Tuple[str, Any]], int]:
    """Parse key-value pairs and nested ``{ ... }`` blocks until ``}`` or EOF."""
    entries: List[Tuple[str, Any]] = []
    n = len(tokens)
    while pos < n:
        tok = tokens[pos]
        if tok == "\n":
            pos += 1
            continue
        if tok == "}":
            return entries, pos + 1

        key = tok
        pos += 1
        values: List[str] = []
        block: Optional[List[Tuple[str, Any]]] = None

        while pos < n:
            cur = tokens[pos]
            if cur == "\n":
                pos += 1
                break
            if cur == "}":
                break
            if cur == "{":
                # Could be either a nested block (key { ... }) or inline brace list
                # like `atomnumbers { 5 17 27 }`! Distinguish by scanning ahead.
                sub_tokens, next_pos = _extract_brace_tokens(tokens, pos + 1)
                if _looks_like_value_list(key, sub_tokens):
                    values.extend(t for t in sub_tokens if t != "\n")
                    pos = next_pos
                else:
                    block, pos = _parse_block(tokens, pos + 1)
                    break
            else:
                values.append(cur)
                pos += 1

        if block is not None:
            entries.append((key, block))
        else:
            entries.append((key, values))
    return entries, pos


def _extract_brace_tokens(tokens: Sequence[str], pos: int) -> Tuple[List[str], int]:
    """Extract raw tokens inside matching ``{ ... }``."""
    depth = 1
    out: List[str] = []
    n = len(tokens)
    while pos < n and depth > 0:
        tok = tokens[pos]
        if tok == "{":
            depth += 1
            out.append(tok)
        elif tok == "}":
            depth -= 1
            if depth > 0:
                out.append(tok)
        else:
            out.append(tok)
        pos += 1
    return out, pos


_VALUE_LIST_KEYS = frozenset(
    {
        "atomnumbers",
        "atomnumbersrange",
        "psfsegid",
        "atomnameresiduerange",
        "axis",
    }
)


def _looks_like_value_list(key: str, sub_tokens: Sequence[str]) -> bool:
    if key.lower() in _VALUE_LIST_KEYS:
        return True
    return False


def _resolve_atom_group(
    entries: Sequence[Tuple[str, Any]],
    atoms: Sequence[TopologyAtomInfo],
    work_dir: Path,
    search_dirs: Sequence[Path],
) -> np.ndarray:
    """Resolve one Colvars atom-group block to sorted 0-based atom indices."""
    indices: List[int] = []
    segids: List[str] = []
    name_res_ranges: List[Tuple[str, int, int]] = []
    atoms_file: Optional[str] = None
    atoms_col: str = "O"
    atoms_col_value: float = 1.0

    for raw_key, val in entries:
        key = raw_key.lower()
        if not isinstance(val, list):
            continue
        if key == "atomnumbers":
            for tok in val:
                indices.append(int(tok) - 1)
        elif key == "atomnumbersrange":
            for tok in val:
                if "-" in tok:
                    lo, hi = tok.split("-", 1)
                    indices.extend(range(int(lo) - 1, int(hi)))
                else:
                    indices.append(int(tok) - 1)
        elif key == "psfsegid":
            segids.extend(str(t) for t in val)
        elif key == "atomnameresiduerange":
            # Format: <atomName> <start>-<end> (or multiple pairs)
            i = 0
            while i + 1 < len(val):
                aname = str(val[i])
                rng = str(val[i + 1])
                if "-" in rng:
                    lo_s, hi_s = rng.split("-", 1)
                    name_res_ranges.append((aname, int(lo_s), int(hi_s)))
                else:
                    rnum = int(rng)
                    name_res_ranges.append((aname, rnum, rnum))
                i += 2
        elif key == "atomsfile" and val:
            atoms_file = " ".join(val)
        elif key == "atomscol" and val:
            atoms_col = str(val[0]).upper()
        elif key == "atomscolvalue" and val:
            atoms_col_value = float(val[0])

    if name_res_ranges:
        # In NAMD Colvars, multiple psfSegID tokens pair 1:1 with atomNameResidueRange
        # lines (or a single psfSegID applies to every range).
        for i, (aname, rlo, rhi) in enumerate(name_res_ranges):
            target_seg = None
            if segids:
                target_seg = segids[i] if i < len(segids) else segids[-1]
            for atom in atoms:
                if atom.name != aname:
                    continue
                if not (rlo <= atom.resseq <= rhi):
                    continue
                if target_seg is not None and atom.segid and atom.segid != target_seg:
                    continue
                indices.append(atom.index)

    if atoms_file is not None:
        pdb_path = resolve_namd_asset_path(atoms_file, work_dir, search_dirs)
        records = parse_pdb_atoms(pdb_path)
        for rec in records:
            col_val = rec.occupancy if atoms_col.startswith("O") else rec.beta
            if abs(col_val - atoms_col_value) < 1e-3:
                indices.append(rec.index)

    if not indices:
        raise ValueError(f"Colvars atom group resolved to zero atoms: {entries}")

    # Preserve unique indices while validating bounds.
    n_atoms = len(atoms)
    deduped = list(dict.fromkeys(indices))
    for idx in deduped:
        if idx < 0 or idx >= n_atoms:
            raise IndexError(
                f"Colvars atom index {idx} (1-based {idx + 1}) is out of range for "
                f"system with {n_atoms} atoms."
            )
    return np.asarray(deduped, dtype=np.int64)


def _extract_ref_positions_A(
    ref_file: str,
    atom_indices: np.ndarray,
    atoms: Sequence[TopologyAtomInfo],
    work_dir: Path,
    search_dirs: Sequence[Path],
) -> np.ndarray:
    """Load reference coordinates (in Å) for ``atom_indices`` from a PDB file."""
    ref_path = resolve_namd_asset_path(ref_file, work_dir, search_dirs)
    records = parse_pdb_atoms(ref_path)
    if not records:
        raise ValueError(f"Reference PDB contains no ATOM records: {ref_path}")

    coords_all = np.array([[r.x_A, r.y_A, r.z_A] for r in records], dtype=np.float64)
    if len(records) == len(atoms) or int(atom_indices.max()) < len(records):
        return coords_all[atom_indices]
    if len(records) == len(atom_indices):
        return coords_all

    # Fallback: match by (segid, resseq, name) or (resseq, name).
    by_full = {(r.segid, r.resseq, r.name): i for i, r in enumerate(records)}
    by_res_name = {(r.resseq, r.name): i for i, r in enumerate(records)}
    mapped: List[int] = []
    for idx in atom_indices:
        a = atoms[int(idx)]
        pos = by_full.get((a.segid, a.resseq, a.name))
        if pos is None:
            pos = by_res_name.get((a.resseq, a.name))
        if pos is None:
            raise ValueError(
                f"Cannot align reference PDB {ref_path} ({len(records)} atoms) "
                f"to Colvars atom {a.index + 1} ({a.segid}:{a.resname}{a.resseq}:{a.name})."
            )
        mapped.append(pos)
    return coords_all[np.asarray(mapped, dtype=np.int64)]


_COMPONENT_KINDS = {
    "distance": "distance",
    "distancez": "distanceZ",
    "angle": "angle",
    "dihedral": "dihedral",
    "rmsd": "rmsd",
    "gyration": "gyration",
    "coordnum": "coordNum",
}

# Colvars components and colvar options this evaluator does not implement. A
# colvar using one is rejected rather than written with a wrong or missing value.
_UNSUPPORTED_COLVAR_KEYS = {
    "distancexy", "distancevec", "distancedir", "distanceinv", "distancepairs",
    "dipoleangle", "dipolemagnitude", "polartheta", "polarphi", "selfcoordnum",
    "groupcoord", "hbond", "eigenvector", "inertia", "inertiaz", "orientation",
    "orientationangle", "orientationproj", "spinangle", "tilt", "eulerphi",
    "eulerpsi", "eulertheta", "alpha", "dihedralpc", "cartesian", "maptotal",
    "gspath", "gzpath", "gspathcv", "gzpathcv", "aspathcv", "azpathcv",
    "linearcombination", "customcolvar", "neuralnetwork", "torchann",
    "customfunction", "scriptedfunction",
}

# Biases change the dynamics in NAMD but are not applied by the OpenMM engine.
_BIAS_KEYS = {
    "harmonic", "harmonicwalls", "linear", "abf", "metadynamics", "alb",
    "histogramrestraint", "opes_metad", "reweightamd",
}


def parse_colvars_file(
    path: str | Path,
    atoms: Sequence[TopologyAtomInfo],
    *,
    work_dir: Optional[Path] = None,
    search_dirs: Sequence[Path] = (),
) -> ColvarsSpec:
    """Parse a NAMD ``colvars.in`` file into executable :class:`ColvarsSpec` objects."""
    colvars_path = Path(path).resolve()
    base_dir = work_dir.resolve() if work_dir is not None else colvars_path.parent
    extra_dirs = list(search_dirs) + [colvars_path.parent]

    text = colvars_path.read_text(encoding="utf-8", errors="ignore")
    tokens = _tokenize_colvars(text)
    top_entries, _ = _parse_block(tokens, 0)

    spec = ColvarsSpec()
    for raw_key, val in top_entries:
        key = raw_key.lower()
        if key in _BIAS_KEYS:
            warnings.warn(
                f"{colvars_path}: Colvars bias '{raw_key}' is ignored by the OpenMM engine; "
                "the simulation runs without it.",
                stacklevel=2,
            )
            continue
        if key == "colvarstrajfrequency" and isinstance(val, list) and val:
            spec.traj_frequency = int(float(val[0]))
        elif key == "colvar" and isinstance(val, list):
            colvar_name: Optional[str] = None
            components: List[CVComponent] = []
            unsupported: List[str] = []
            for sub_key, sub_val in val:
                sk = sub_key.lower()
                if sk == "name" and isinstance(sub_val, list) and sub_val:
                    colvar_name = str(sub_val[0])
                elif sk in _COMPONENT_KINDS and isinstance(sub_val, list):
                    kind = _COMPONENT_KINDS[sk]
                    comp = _parse_component(kind, sub_val, atoms, base_dir, extra_dirs)
                    components.append(comp)
                elif sk in _UNSUPPORTED_COLVAR_KEYS:
                    unsupported.append(sub_key)
            if colvar_name is None:
                colvar_name = f"colvar_{len(spec.colvars) + 1}"
            if unsupported:
                raise ValueError(
                    f"{colvars_path}: colvar {colvar_name!r} uses {', '.join(unsupported)}, "
                    "which the OpenMM Colvars evaluator does not support. Supported components: "
                    + ", ".join(sorted(set(_COMPONENT_KINDS.values()))) + "."
                )
            if components:
                spec.colvars.append(ColvarDefinition(name=colvar_name, components=components))
    return spec


def _parse_component(
    kind: str,
    entries: Sequence[Tuple[str, Any]],
    atoms: Sequence[TopologyAtomInfo],
    work_dir: Path,
    search_dirs: Sequence[Path],
) -> CVComponent:
    coeff = 1.0
    exp = 1.0
    force_no_pbc = False
    ref_file: Optional[str] = None
    axis: Optional[np.ndarray] = None
    cutoff_A = 4.0  # Colvars coordNum default
    exp_numer = 6
    exp_denom = 12

    groups_by_name: Dict[str, np.ndarray] = {}

    for raw_key, val in entries:
        key = raw_key.lower()
        if key in ("group1", "group2", "group3", "group4", "atoms", "main", "ref") and isinstance(val, list):
            groups_by_name[key] = _resolve_atom_group(val, atoms, work_dir, search_dirs)
        elif key == "componentcoeff" and isinstance(val, list) and val:
            coeff = float(val[0])
        elif key == "componentexp" and isinstance(val, list) and val:
            exp = float(val[0])
        elif key == "forcenopbc" and isinstance(val, list) and val:
            force_no_pbc = str(val[0]).lower() in ("on", "yes", "true", "1")
        elif key == "refpositionsfile" and isinstance(val, list) and val:
            ref_file = " ".join(val)
        elif key == "axis" and isinstance(val, list) and len(val) >= 3:
            vec = np.array([float(val[0]), float(val[1]), float(val[2])], dtype=np.float64)
            norm = float(np.linalg.norm(vec))
            axis = vec / norm if norm > 0 else np.array([0.0, 0.0, 1.0])
        elif key == "cutoff" and isinstance(val, list) and val:
            cutoff_A = float(val[0])
        elif key == "expnumer" and isinstance(val, list) and val:
            exp_numer = int(float(val[0]))
        elif key == "expdenom" and isinstance(val, list) and val:
            exp_denom = int(float(val[0]))

    if kind == "distance":
        groups = [groups_by_name["group1"], groups_by_name["group2"]]
    elif kind == "distanceZ":
        groups = [groups_by_name["main"], groups_by_name["ref"]]
        if axis is None:
            axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    elif kind == "angle":
        groups = [
            groups_by_name["group1"],
            groups_by_name["group2"],
            groups_by_name["group3"],
        ]
    elif kind == "dihedral":
        groups = [
            groups_by_name["group1"],
            groups_by_name["group2"],
            groups_by_name["group3"],
            groups_by_name["group4"],
        ]
    elif kind == "rmsd":
        atom_idx = groups_by_name["atoms"]
        if ref_file is None:
            raise ValueError("Colvars RMSD component requires refPositionsFile.")
        ref_pos = _extract_ref_positions_A(ref_file, atom_idx, atoms, work_dir, search_dirs)
        return CVComponent(
            kind="rmsd",
            groups=[atom_idx],
            coeff=coeff,
            exp=exp,
            force_no_pbc=force_no_pbc,
            ref_positions_A=ref_pos,
        )
    elif kind == "gyration":
        groups = [groups_by_name["atoms"]]
    elif kind == "coordNum":
        groups = [groups_by_name["group1"], groups_by_name["group2"]]
    else:
        raise ValueError(f"Unsupported Colvars component kind: {kind!r}")

    return CVComponent(
        kind=kind,
        groups=groups,
        coeff=coeff,
        exp=exp,
        force_no_pbc=force_no_pbc,
        axis=axis,
        cutoff_A=cutoff_A,
        exp_numer=exp_numer,
        exp_denom=exp_denom,
    )


# =========================================================
# === Declarative YAML CV Loader ===
# =========================================================


def _resolve_yaml_group(
    spec: Any,
    mdtraj_topology: Any,
    n_atoms: int,
) -> np.ndarray:
    """Resolve a YAML atom group: MDTraj selection string, 0-based index list, or mapping."""
    if isinstance(spec, str):
        if mdtraj_topology is None:
            raise ValueError(
                f"MDTraj topology is required to evaluate atom selection {spec!r}."
            )
        idx = mdtraj_topology.select(spec)
        if idx.size == 0:
            raise ValueError(f"CV selection {spec!r} matched zero atoms.")
        return np.asarray(idx, dtype=np.int64)
    if isinstance(spec, Mapping):
        if "selection" in spec:
            return _resolve_yaml_group(spec["selection"], mdtraj_topology, n_atoms)
        if "atom_indices" in spec:
            arr = np.asarray([int(i) for i in spec["atom_indices"]], dtype=np.int64)
        elif "atom_numbers" in spec:
            arr = np.asarray([int(i) - 1 for i in spec["atom_numbers"]], dtype=np.int64)
        else:
            raise ValueError(f"Unsupported YAML atom group mapping: {spec!r}")
    elif isinstance(spec, (list, tuple)):
        arr = np.asarray([int(i) for i in spec], dtype=np.int64)
    else:
        raise TypeError(f"Unsupported YAML atom group specification: {spec!r}")

    if arr.size == 0:
        raise ValueError("CV atom group must contain at least one atom.")
    if int(arr.min()) < 0 or int(arr.max()) >= n_atoms:
        raise IndexError(f"CV atom index out of range [0, {n_atoms - 1}]: {arr}")
    return arr


def parse_yaml_cvs(
    cv_list: Sequence[Mapping[str, Any]],
    atoms: Sequence[TopologyAtomInfo],
    *,
    mdtraj_topology: Any = None,
    traj_frequency: int = 100,
    work_dir: Optional[Path] = None,
    search_dirs: Sequence[Path] = (),
) -> ColvarsSpec:
    """Build a :class:`ColvarsSpec` from a YAML list of CV definitions."""
    base_dir = work_dir.resolve() if work_dir is not None else Path.cwd()
    spec = ColvarsSpec(traj_frequency=int(traj_frequency))
    n_atoms = len(atoms)

    for entry in cv_list:
        name = str(entry["name"])
        raw_components = entry.get("components")
        if raw_components is None:
            raw_components = [entry]
        components: List[CVComponent] = []
        for comp_cfg in raw_components:
            kind_raw = str(comp_cfg["type"]).strip().lower()
            kind = _COMPONENT_KINDS.get(kind_raw)
            if kind is None:
                raise ValueError(
                    f"Unsupported YAML CV type {comp_cfg['type']!r}; "
                    f"choose from {', '.join(sorted(_COMPONENT_KINDS))}."
                )
            coeff = float(comp_cfg.get("coeff", 1.0))
            exp = float(comp_cfg.get("exp", 1.0))
            force_no_pbc = bool(comp_cfg.get("force_no_pbc", False))

            if kind == "distance":
                groups = [
                    _resolve_yaml_group(comp_cfg["group1"], mdtraj_topology, n_atoms),
                    _resolve_yaml_group(comp_cfg["group2"], mdtraj_topology, n_atoms),
                ]
                components.append(
                    CVComponent(kind=kind, groups=groups, coeff=coeff, exp=exp, force_no_pbc=force_no_pbc)
                )
            elif kind == "distanceZ":
                groups = [
                    _resolve_yaml_group(comp_cfg["main"], mdtraj_topology, n_atoms),
                    _resolve_yaml_group(comp_cfg["ref"], mdtraj_topology, n_atoms),
                ]
                axis_raw = comp_cfg.get("axis", [0.0, 0.0, 1.0])
                vec = np.asarray(axis_raw, dtype=np.float64)
                axis = vec / np.linalg.norm(vec)
                components.append(
                    CVComponent(
                        kind=kind,
                        groups=groups,
                        coeff=coeff,
                        exp=exp,
                        force_no_pbc=force_no_pbc,
                        axis=axis,
                    )
                )
            elif kind == "angle":
                groups = [
                    _resolve_yaml_group(comp_cfg["group1"], mdtraj_topology, n_atoms),
                    _resolve_yaml_group(comp_cfg["group2"], mdtraj_topology, n_atoms),
                    _resolve_yaml_group(comp_cfg["group3"], mdtraj_topology, n_atoms),
                ]
                components.append(
                    CVComponent(kind=kind, groups=groups, coeff=coeff, exp=exp, force_no_pbc=force_no_pbc)
                )
            elif kind == "dihedral":
                groups = [
                    _resolve_yaml_group(comp_cfg["group1"], mdtraj_topology, n_atoms),
                    _resolve_yaml_group(comp_cfg["group2"], mdtraj_topology, n_atoms),
                    _resolve_yaml_group(comp_cfg["group3"], mdtraj_topology, n_atoms),
                    _resolve_yaml_group(comp_cfg["group4"], mdtraj_topology, n_atoms),
                ]
                components.append(
                    CVComponent(kind=kind, groups=groups, coeff=coeff, exp=exp, force_no_pbc=force_no_pbc)
                )
            elif kind == "rmsd":
                group_spec = comp_cfg.get("atoms", comp_cfg.get("selection"))
                atom_idx = _resolve_yaml_group(group_spec, mdtraj_topology, n_atoms)
                ref_pdb = comp_cfg.get("reference_pdb", comp_cfg.get("ref_positions_file"))
                if not ref_pdb:
                    raise ValueError(f"YAML RMSD CV {name!r} requires reference_pdb.")
                ref_pos = _extract_ref_positions_A(str(ref_pdb), atom_idx, atoms, base_dir, search_dirs)
                components.append(
                    CVComponent(
                        kind=kind,
                        groups=[atom_idx],
                        coeff=coeff,
                        exp=exp,
                        force_no_pbc=force_no_pbc,
                        ref_positions_A=ref_pos,
                    )
                )
            elif kind == "gyration":
                group_spec = comp_cfg.get("atoms", comp_cfg.get("selection"))
                atom_idx = _resolve_yaml_group(group_spec, mdtraj_topology, n_atoms)
                components.append(
                    CVComponent(kind=kind, groups=[atom_idx], coeff=coeff, exp=exp, force_no_pbc=force_no_pbc)
                )
            elif kind == "coordNum":
                groups = [
                    _resolve_yaml_group(comp_cfg["group1"], mdtraj_topology, n_atoms),
                    _resolve_yaml_group(comp_cfg["group2"], mdtraj_topology, n_atoms),
                ]
                components.append(
                    CVComponent(
                        kind=kind,
                        groups=groups,
                        coeff=coeff,
                        exp=exp,
                        force_no_pbc=force_no_pbc,
                        cutoff_A=float(comp_cfg.get("cutoff_A", 4.0)),
                        exp_numer=int(comp_cfg.get("exp_numer", 6)),
                        exp_denom=int(comp_cfg.get("exp_denom", 12)),
                    )
                )
        spec.colvars.append(ColvarDefinition(name=name, components=components))
    return spec


# =========================================================
# === Fast NumPy CV Evaluation (Angstrom / Degree units) ===
# =========================================================


def _group_com(positions_A: np.ndarray, indices: np.ndarray, masses: np.ndarray) -> np.ndarray:
    if indices.size == 1:
        return positions_A[indices[0]]
    m = masses[indices]
    total = float(m.sum())
    if total <= 0.0:
        return positions_A[indices].mean(axis=0)
    return (positions_A[indices] * m[:, None]).sum(axis=0) / total


def _minimum_image_vec(dr: np.ndarray, box_lengths_A: Optional[np.ndarray]) -> np.ndarray:
    if box_lengths_A is None:
        return dr
    return dr - box_lengths_A * np.round(dr / box_lengths_A)


def _kabsch_rmsd_A(coords_A: np.ndarray, ref_A: np.ndarray) -> float:
    """Compute optimal superposition RMSD in Angstroms via Kabsch SVD."""
    p = coords_A - coords_A.mean(axis=0, keepdims=True)
    q = ref_A - ref_A.mean(axis=0, keepdims=True)
    h = p.T @ q
    u, _, vt = np.linalg.svd(h)
    d = np.linalg.det(vt.T @ u.T)
    rot = vt.T @ np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0]) @ u.T
    aligned = p @ rot.T
    diff = aligned - q
    return float(math.sqrt(max(0.0, float(np.mean(np.sum(diff * diff, axis=1))))))


def _evaluate_component(
    comp: CVComponent,
    positions_A: np.ndarray,
    masses: np.ndarray,
    box_lengths_A: Optional[np.ndarray],
) -> float:
    box = None if comp.force_no_pbc else box_lengths_A

    if comp.kind == "distance":
        c1 = _group_com(positions_A, comp.groups[0], masses)
        c2 = _group_com(positions_A, comp.groups[1], masses)
        dr = _minimum_image_vec(c2 - c1, box)
        return float(np.linalg.norm(dr))

    if comp.kind == "distanceZ":
        c_main = _group_com(positions_A, comp.groups[0], masses)
        c_ref = _group_com(positions_A, comp.groups[1], masses)
        dr = _minimum_image_vec(c_main - c_ref, box)
        assert comp.axis is not None
        return float(np.dot(dr, comp.axis))

    if comp.kind == "angle":
        c1 = _group_com(positions_A, comp.groups[0], masses)
        c2 = _group_com(positions_A, comp.groups[1], masses)
        c3 = _group_com(positions_A, comp.groups[2], masses)
        v1 = _minimum_image_vec(c1 - c2, box)
        v2 = _minimum_image_vec(c3 - c2, box)
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 == 0.0 or n2 == 0.0:
            return 0.0
        cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        return math.degrees(math.acos(cos_theta))

    if comp.kind == "dihedral":
        c1 = _group_com(positions_A, comp.groups[0], masses)
        c2 = _group_com(positions_A, comp.groups[1], masses)
        c3 = _group_com(positions_A, comp.groups[2], masses)
        c4 = _group_com(positions_A, comp.groups[3], masses)
        # Praxeolitic formula (matches IUPAC / NAMD Colvars / MDTraj convention):
        # b0 points 2 -> 1, b1 points 2 -> 3, b2 points 3 -> 4
        b0 = _minimum_image_vec(c1 - c2, box)
        b1 = _minimum_image_vec(c3 - c2, box)
        b2 = _minimum_image_vec(c4 - c3, box)
        b1_norm = float(np.linalg.norm(b1))
        if b1_norm == 0.0:
            return 0.0
        b1_u = b1 / b1_norm
        v = b0 - np.dot(b0, b1_u) * b1_u
        w = b2 - np.dot(b2, b1_u) * b1_u
        x = float(np.dot(v, w))
        y = float(np.dot(np.cross(b1_u, v), w))
        return math.degrees(math.atan2(y, x))

    if comp.kind == "rmsd":
        assert comp.ref_positions_A is not None
        coords = positions_A[comp.groups[0]]
        return _kabsch_rmsd_A(coords, comp.ref_positions_A)

    if comp.kind == "gyration":
        # Colvars: unweighted, about the group's centre of geometry.
        coords = positions_A[comp.groups[0]]
        diff = coords - coords.mean(axis=0, keepdims=True)
        return float(math.sqrt(float(np.mean(np.sum(diff * diff, axis=1)))))

    if comp.kind == "coordNum":
        p1 = positions_A[comp.groups[0]]
        p2 = positions_A[comp.groups[1]]
        diff = p1[:, None, :] - p2[None, :, :]
        if box is not None:
            diff = diff - box[None, None, :] * np.round(diff / box[None, None, :])
        dist = np.linalg.norm(diff, axis=-1)
        x = dist / comp.cutoff_A
        # Avoid 0/0 when x == 1.0 using L'Hopital limit n/m
        n_exp = comp.exp_numer
        m_exp = comp.exp_denom
        near_one = np.abs(x - 1.0) < 1e-6
        safe_x = np.where(near_one, 0.5, x)
        val = (1.0 - safe_x**n_exp) / (1.0 - safe_x**m_exp)
        val = np.where(near_one, n_exp / m_exp, val)
        return float(np.sum(val))

    raise ValueError(f"Unsupported CV component kind: {comp.kind!r}")


class ColvarsEvaluator:
    """Reusable evaluator that computes all configured CVs for a coordinate frame."""

    def __init__(self, spec: ColvarsSpec, atoms: Sequence[TopologyAtomInfo]) -> None:
        self.spec = spec
        self.masses = np.asarray([a.mass for a in atoms], dtype=np.float64)
        self.column_names = [cv.name for cv in spec.colvars]

    def evaluate_frame(
        self,
        positions_A: np.ndarray,
        box_lengths_A: Optional[np.ndarray] = None,
    ) -> List[float]:
        """Evaluate every colvar for one coordinate frame (in Angstroms)."""
        values: List[float] = []
        for colvar in self.spec.colvars:
            total = 0.0
            for comp in colvar.components:
                v = _evaluate_component(comp, positions_A, self.masses, box_lengths_A)
                if comp.exp != 1.0:
                    v = v**comp.exp
                total += comp.coeff * v
            values.append(total)
        return values


def format_colvars_header(column_names: Sequence[str]) -> str:
    """Format a NAMD-compatible ``.colvars.traj`` column header line."""
    cols = ["step"] + list(column_names)
    return "# " + " ".join(f"{c:>22s}" if i > 0 else f"{c:>10s}" for i, c in enumerate(cols)) + "\n"


def format_colvars_row(step: int, values: Sequence[float]) -> str:
    """Format one NAMD-compatible ``.colvars.traj`` numeric row."""
    vals = " ".join(f"{v:22.14e}" for v in values)
    return f"{int(step):12d} {vals}\n"


class OpenMMColvarsReporter:
    """OpenMM Simulation reporter that writes NAMD-compatible ``.colvars.traj`` files."""

    def __init__(
        self,
        file_path: str | Path,
        report_interval: int,
        evaluator: ColvarsEvaluator,
        *,
        is_periodic: bool = True,
        append: bool = False,
    ) -> None:
        self._path = Path(file_path)
        self._report_interval = int(report_interval)
        self._evaluator = evaluator
        self._is_periodic = bool(is_periodic)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        self._handle = self._path.open(mode, encoding="utf-8")
        if not append or self._path.stat().st_size == 0:
            self._handle.write(format_colvars_header(self._evaluator.column_names))
            self._handle.flush()

    def describeNextReport(self, simulation: Any):
        steps = self._report_interval - (simulation.currentStep % self._report_interval)
        return {"steps": steps, "periodic": False, "include": ["positions"]}

    def report(self, simulation: Any, state: Any) -> None:
        import openmm.unit as unit

        pos_A = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        box_lengths_A: Optional[np.ndarray] = None
        if self._is_periodic:
            vecs = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
            # Rectangular box lengths along diagonal
            if np.allclose(vecs - np.diag(np.diag(vecs)), 0.0, atol=1e-4):
                box_lengths_A = np.diag(vecs).astype(np.float64)
        values = self._evaluator.evaluate_frame(pos_A, box_lengths_A)
        self._handle.write(format_colvars_row(simulation.currentStep, values))
        self._handle.flush()

    def close(self) -> None:
        if self._handle and not self._handle.closed:
            self._handle.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def evaluate_trajectory_colvars(
    traj: Any,
    spec: ColvarsSpec,
    atoms: Sequence[TopologyAtomInfo],
    output_path: str | Path,
    *,
    step_interval: int = 1,
    first_step: int = 1,
) -> Path:
    """Evaluate a :class:`ColvarsSpec` over an MDTraj Trajectory and write ``.colvars.traj``."""
    evaluator = ColvarsEvaluator(spec, atoms)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    has_box = traj.unitcell_lengths is not None
    with out.open("w", encoding="utf-8") as handle:
        handle.write(format_colvars_header(evaluator.column_names))
        for frame_idx in range(traj.n_frames):
            pos_A = traj.xyz[frame_idx] * 10.0  # nm -> Angstrom
            box_A = (
                traj.unitcell_lengths[frame_idx].astype(np.float64) * 10.0
                if has_box
                else None
            )
            values = evaluator.evaluate_frame(pos_A, box_A)
            step = first_step + frame_idx * step_interval
            handle.write(format_colvars_row(step, values))
    return out
