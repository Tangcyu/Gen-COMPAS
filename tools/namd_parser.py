"""Parsers and binary I/O helpers for NAMD configuration, restart, and PDB files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import struct
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# NAMD internal velocity unit conversion factor:
# 1 NAMD velocity unit = 20.45482706 Angstrom / ps = 2.045482706 nm / ps
NAMD_VEL_TO_ANGSTROM_PER_PS = 20.45482706
NAMD_VEL_TO_NM_PER_PS = NAMD_VEL_TO_ANGSTROM_PER_PS * 0.1


@dataclass
class DcdSelectionSpec:
    """One NAMD ``dcdSelection`` subset trajectory definition."""

    tag: str
    input_file: Optional[str] = None
    freq: Optional[int] = None
    output_file: Optional[str] = None


@dataclass
class ParsedNamdConfig:
    """Subset of NAMD configuration parameters relevant to OpenMM execution."""

    source_path: Path
    variables: Dict[str, str] = field(default_factory=dict)

    # Topology & coordinates
    structure: Optional[str] = None
    parmfile: Optional[str] = None
    amber: bool = False
    para_type_charmm: bool = True
    coordinates: Optional[str] = None
    bin_coordinates: Optional[str] = None
    bin_velocities: Optional[str] = None
    extended_system: Optional[str] = None
    cell_basis_vectors: Optional[Tuple[Tuple[float, float, float], ...]] = None
    parameters: List[str] = field(default_factory=list)

    # Outputs
    output_name: str = "output"
    dcd_freq: int = 500
    dcd_unit_cell: bool = True
    dcd_selection_enabled: bool = False
    dcd_selections: Dict[str, DcdSelectionSpec] = field(default_factory=dict)

    # Nonbonded
    exclude: str = "scaled1-4"
    scaling_1_4: float = 1.0
    switching: bool = False
    vdw_force_switching: bool = False
    cutoff_A: float = 12.0
    switchdist_A: Optional[float] = None
    pme: bool = False
    pme_grid_spacing_A: Optional[float] = None

    # Integrator & constraints
    timestep_fs: float = 2.0
    rigid_bonds: str = "none"

    # Thermostat
    temperature_K: Optional[float] = None
    langevin: bool = False
    langevin_temp_K: Optional[float] = None
    langevin_damping_per_ps: float = 1.0

    # Barostat
    langevin_piston: bool = False
    langevin_piston_target_bar: float = 1.01325
    use_flexible_cell: bool = False
    use_constant_ratio: bool = False
    use_constant_area: bool = False

    # Colvars
    colvars: bool = False
    colvars_config: Optional[str] = None

    # Targeted MD
    tmd: bool = False
    tmd_k: Optional[float] = None
    tmd_file: Optional[str] = None
    tmd_last_step: Optional[int] = None
    tmd_output_freq: int = 100
    tmd_final_rmsd_A: float = 0.0

    # Run control
    minimize_steps: int = 0
    run_steps: int = 0

    @property
    def effective_temperature_K(self) -> float:
        if self.langevin_temp_K is not None:
            return self.langevin_temp_K
        if self.temperature_K is not None:
            return self.temperature_K
        return 300.0


def _strip_comment_and_semicolon(line: str) -> str:
    """Remove inline NAMD/Tcl comments and trailing statement semicolons."""
    result: List[str] = []
    in_quotes = False
    quote_char = ""
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_quotes:
            result.append(ch)
            if ch == quote_char:
                in_quotes = False
        else:
            if ch in ('"', "'"):
                in_quotes = True
                quote_char = ch
                result.append(ch)
            elif ch == "#":
                break
            elif ch == ";":
                # In NAMD/Tcl, `;# comment` or trailing `;` terminates the command.
                rest = line[i + 1 :].lstrip()
                if not rest or rest.startswith("#"):
                    break
                result.append(" ")
            else:
                result.append(ch)
        i += 1
    return "".join(result).strip()


def _expand_tcl_vars(text: str, variables: Mapping[str, str]) -> str:
    """Expand ``$var`` and ``${var}`` tokens using parsed Tcl ``set`` values."""

    def replace_braced(match: re.Match[str]) -> str:
        name = match.group(1)
        return variables.get(name, match.group(0))

    def replace_plain(match: re.Match[str]) -> str:
        name = match.group(1)
        return variables.get(name, match.group(0))

    expanded = re.sub(r"\$\{([A-Za-z0-9_]+)\}", replace_braced, text)
    expanded = re.sub(r"\$([A-Za-z0-9_]+)", replace_plain, expanded)
    return expanded


def _parse_bool(value: str) -> bool:
    norm = value.strip().lower()
    if norm in ("on", "yes", "true", "1"):
        return True
    if norm in ("off", "no", "false", "0"):
        return False
    raise ValueError(f"Expected boolean NAMD flag, got {value!r}.")


def _tokenize_line(text: str) -> List[str]:
    """Tokenize one cleaned NAMD config line, preserving quoted strings."""
    tokens: List[str] = []
    current: List[str] = []
    in_quote: Optional[str] = None
    for ch in text:
        if in_quote is not None:
            if ch == in_quote:
                in_quote = None
            else:
                current.append(ch)
        else:
            if ch in ('"', "'"):
                in_quote = ch
            elif ch.isspace():
                if current:
                    tokens.append("".join(current))
                    current = []
            else:
                current.append(ch)
    if current:
        tokens.append("".join(current))
    return tokens


def parse_namd_config(
    path: str | Path,
    extra_variables: Optional[Mapping[str, str]] = None,
) -> ParsedNamdConfig:
    """Parse a NAMD ``.conf`` file into structured simulation settings."""
    conf_path = Path(path).resolve()
    text = conf_path.read_text(encoding="utf-8", errors="ignore")

    cfg = ParsedNamdConfig(source_path=conf_path)
    if extra_variables:
        cfg.variables.update({str(k): str(v) for k, v in extra_variables.items()})

    cell_vecs: Dict[int, Tuple[float, float, float]] = {}

    for raw_line in text.splitlines():
        cleaned = _strip_comment_and_semicolon(raw_line)
        if not cleaned:
            continue

        # Handle Tcl ``set var value`` before expanding variables on value.
        tokens = _tokenize_line(cleaned)
        if not tokens:
            continue

        keyword = tokens[0].lower()
        if keyword == "set" and len(tokens) >= 3:
            var_name = tokens[1]
            raw_val = " ".join(tokens[2:])
            cfg.variables[var_name] = _expand_tcl_vars(raw_val, cfg.variables)
            continue

        # Skip Tcl control-flow lines (if/else/source/etc.) gracefully.
        if keyword in ("if", "else", "elseif", "foreach", "proc", "{", "}"):
            continue

        expanded_tokens = [_expand_tcl_vars(tok, cfg.variables) for tok in tokens]
        if len(expanded_tokens) < 2:
            continue
        val = expanded_tokens[1]

        if keyword == "structure":
            cfg.structure = val
        elif keyword == "parmfile":
            cfg.parmfile = val
        elif keyword == "amber":
            cfg.amber = _parse_bool(val)
        elif keyword == "paratypecharmm":
            cfg.para_type_charmm = _parse_bool(val)
        elif keyword == "coordinates":
            cfg.coordinates = val
        elif keyword == "bincoordinates":
            cfg.bin_coordinates = val
        elif keyword == "binvelocities":
            cfg.bin_velocities = val
        elif keyword == "extendedsystem":
            cfg.extended_system = val
        elif keyword in ("cellbasisvector1", "cellbasisvector2", "cellbasisvector3"):
            if len(expanded_tokens) >= 4:
                idx = int(keyword[-1]) - 1
                cell_vecs[idx] = (
                    float(expanded_tokens[1]),
                    float(expanded_tokens[2]),
                    float(expanded_tokens[3]),
                )
        elif keyword == "parameters":
            cfg.parameters.append(val)
        elif keyword == "outputname":
            cfg.output_name = val
        elif keyword == "dcdfreq":
            cfg.dcd_freq = int(float(val))
        elif keyword == "dcdunitcell":
            cfg.dcd_unit_cell = _parse_bool(val)
        elif keyword == "dcdselection":
            cfg.dcd_selection_enabled = _parse_bool(val)
        elif keyword == "dcdselectioninputfile" and len(expanded_tokens) >= 3:
            tag, path_val = expanded_tokens[1], expanded_tokens[2]
            spec = cfg.dcd_selections.setdefault(tag, DcdSelectionSpec(tag=tag))
            spec.input_file = path_val
        elif keyword == "dcdselectionfreq" and len(expanded_tokens) >= 3:
            tag, freq_val = expanded_tokens[1], expanded_tokens[2]
            spec = cfg.dcd_selections.setdefault(tag, DcdSelectionSpec(tag=tag))
            spec.freq = int(float(freq_val))
        elif keyword == "dcdselectionfile" and len(expanded_tokens) >= 3:
            tag, file_val = expanded_tokens[1], expanded_tokens[2]
            spec = cfg.dcd_selections.setdefault(tag, DcdSelectionSpec(tag=tag))
            spec.output_file = file_val
        elif keyword == "exclude":
            cfg.exclude = val.lower()
        elif keyword == "1-4scaling":
            cfg.scaling_1_4 = float(val)
        elif keyword == "switching":
            cfg.switching = _parse_bool(val)
        elif keyword == "vdwforceswitching":
            cfg.vdw_force_switching = _parse_bool(val)
        elif keyword == "cutoff":
            cfg.cutoff_A = float(val)
        elif keyword == "switchdist":
            cfg.switchdist_A = float(val)
        elif keyword == "pme":
            cfg.pme = _parse_bool(val)
        elif keyword == "pmegridspacing":
            cfg.pme_grid_spacing_A = float(val)
        elif keyword == "timestep":
            cfg.timestep_fs = float(val)
        elif keyword == "rigidbonds":
            cfg.rigid_bonds = val.lower()
        elif keyword == "temperature":
            cfg.temperature_K = float(val)
        elif keyword == "langevin":
            cfg.langevin = _parse_bool(val)
        elif keyword == "langevintemp":
            cfg.langevin_temp_K = float(val)
        elif keyword == "langevindamping":
            cfg.langevin_damping_per_ps = float(val)
        elif keyword == "langevinpiston":
            cfg.langevin_piston = _parse_bool(val)
        elif keyword == "langevinpistontarget":
            cfg.langevin_piston_target_bar = float(val)
        elif keyword == "useflexiblecell":
            cfg.use_flexible_cell = _parse_bool(val)
        elif keyword == "useconstantratio":
            cfg.use_constant_ratio = _parse_bool(val)
        elif keyword == "useconstantarea":
            cfg.use_constant_area = _parse_bool(val)
        elif keyword == "colvars":
            cfg.colvars = _parse_bool(val)
        elif keyword == "colvarsconfig":
            cfg.colvars_config = val
        elif keyword == "tmd":
            cfg.tmd = _parse_bool(val)
        elif keyword == "tmdk":
            cfg.tmd_k = float(val)
        elif keyword == "tmdfile":
            cfg.tmd_file = val
        elif keyword == "tmdlaststep":
            cfg.tmd_last_step = int(float(val))
        elif keyword == "tmdoutputfreq":
            cfg.tmd_output_freq = int(float(val))
        elif keyword == "tmdfinalrmsd":
            cfg.tmd_final_rmsd_A = float(val)
        elif keyword == "minimize":
            cfg.minimize_steps = int(float(val))
        elif keyword == "run":
            cfg.run_steps = int(float(val))

    if len(cell_vecs) == 3:
        cfg.cell_basis_vectors = (cell_vecs[0], cell_vecs[1], cell_vecs[2])

    return cfg


def resolve_namd_asset_path(
    raw_path: str,
    work_dir: Path,
    search_dirs: Sequence[Path] = (),
) -> Path:
    """Resolve a path referenced inside a NAMD ``.conf`` or ``colvars.in`` file.

    Handles both normal relative paths and stale absolute paths from another
    workstation (such as ``/home/.../toppar/par_all36m_prot.prm``) by falling
    back to local ``TOP_files`` / ``toppar`` subdirectories when needed.
    """
    candidate = Path(raw_path)
    if candidate.is_absolute():
        if candidate.exists():
            return candidate.resolve()
    else:
        rel = (work_dir / candidate).resolve()
        if rel.exists():
            return rel

    basename = candidate.name
    fallback_dirs: List[Path] = [
        work_dir,
        work_dir / "TOP_files",
        work_dir / "TOP_files" / "toppar",
        work_dir / "toppar",
    ]
    for d in search_dirs:
        fallback_dirs.extend([d, d / "TOP_files", d / "TOP_files" / "toppar", d / "toppar"])

    for directory in fallback_dirs:
        probe = directory / basename
        if probe.exists():
            return probe.resolve()

    raise FileNotFoundError(
        f"Could not locate NAMD asset {raw_path!r} relative to {work_dir}."
    )


def read_namd_bin(path: str | Path) -> np.ndarray:
    """Read a NAMD binary ``.coor`` or ``.vel`` file into an ``(N, 3)`` float64 array."""
    file_path = Path(path)
    raw = file_path.read_bytes()
    if len(raw) < 4:
        raise ValueError(f"NAMD binary file is too small: {file_path}")

    n_atoms_le = struct.unpack("<i", raw[:4])[0]
    expected_le = 4 + n_atoms_le * 3 * 8
    if n_atoms_le > 0 and len(raw) == expected_le:
        return np.frombuffer(raw, dtype="<f8", offset=4).reshape(n_atoms_le, 3).copy()

    n_atoms_be = struct.unpack(">i", raw[:4])[0]
    expected_be = 4 + n_atoms_be * 3 * 8
    if n_atoms_be > 0 and len(raw) == expected_be:
        return np.frombuffer(raw, dtype=">f8", offset=4).reshape(n_atoms_be, 3).astype(np.float64)

    raise ValueError(
        f"Invalid NAMD binary coordinate/velocity file {file_path}: "
        f"size={len(raw)}, header_le={n_atoms_le}, header_be={n_atoms_be}"
    )


def write_namd_bin(path: str | Path, data: np.ndarray) -> None:
    """Write an ``(N, 3)`` float64 array as a little-endian NAMD binary ``.coor``/``.vel`` file."""
    arr = np.asarray(data, dtype="<f8")
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected shape (N, 3) for NAMD binary file, got {arr.shape}.")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as handle:
        handle.write(struct.pack("<i", int(arr.shape[0])))
        handle.write(arr.tobytes())


def read_xsc(path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read a NAMD ``.xsc`` file and return ``(box_vectors_A (3, 3), origin_A (3,))``."""
    xsc_path = Path(path)
    last_data: Optional[List[float]] = None
    with xsc_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) >= 13:
                last_data = [float(x) for x in parts[:13]]
    if last_data is None:
        raise ValueError(f"No periodic cell record found in XSC file: {xsc_path}")
    vectors = np.array(
        [
            [last_data[1], last_data[2], last_data[3]],
            [last_data[4], last_data[5], last_data[6]],
            [last_data[7], last_data[8], last_data[9]],
        ],
        dtype=np.float64,
    )
    origin = np.array([last_data[10], last_data[11], last_data[12]], dtype=np.float64)
    return vectors, origin


def write_xsc(
    path: str | Path,
    box_vectors_A: np.ndarray,
    step: int = 0,
    origin_A: Sequence[float] = (0.0, 0.0, 0.0),
) -> None:
    """Write a NAMD ``.xsc`` extended-system periodic-cell file."""
    vecs = np.asarray(box_vectors_A, dtype=np.float64).reshape(3, 3)
    org = np.asarray(origin_A, dtype=np.float64).reshape(3)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = "# NAMD extended system configuration output file\n"
    labels = "#$LABELS step a_x a_y a_z b_x b_y b_z c_x c_y c_z o_x o_y o_z\n"
    row = (
        f"{int(step)} "
        f"{vecs[0, 0]:.10g} {vecs[0, 1]:.10g} {vecs[0, 2]:.10g} "
        f"{vecs[1, 0]:.10g} {vecs[1, 1]:.10g} {vecs[1, 2]:.10g} "
        f"{vecs[2, 0]:.10g} {vecs[2, 1]:.10g} {vecs[2, 2]:.10g} "
        f"{org[0]:.10g} {org[1]:.10g} {org[2]:.10g}\n"
    )
    out_path.write_text(header + labels + row, encoding="utf-8")


@dataclass(frozen=True)
class PdbAtomRecord:
    """Fixed-width PDB atom metadata including occupancy and beta columns."""

    index: int
    name: str
    resname: str
    chain_id: str
    resseq: int
    x_A: float
    y_A: float
    z_A: float
    occupancy: float
    beta: float
    segid: str


def parse_pdb_atoms(path: str | Path) -> List[PdbAtomRecord]:
    """Parse ``ATOM``/``HETATM`` records from a PDB file preserving occupancy and beta."""
    pdb_path = Path(path)
    records: List[PdbAtomRecord] = []
    with pdb_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
                continue
            if len(line) < 54:
                continue
            name = line[12:16].strip()
            resname = line[17:21].strip()
            chain_id = line[21:22].strip()
            resseq_text = line[22:26].strip()
            try:
                resseq = int(resseq_text)
            except ValueError:
                resseq = 0
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            occ_text = line[54:60].strip() if len(line) >= 60 else ""
            beta_text = line[60:66].strip() if len(line) >= 66 else ""
            segid = line[72:76].strip() if len(line) >= 76 else ""
            occupancy = float(occ_text) if occ_text else 0.0
            beta = float(beta_text) if beta_text else 0.0
            records.append(
                PdbAtomRecord(
                    index=len(records),
                    name=name,
                    resname=resname,
                    chain_id=chain_id,
                    resseq=resseq,
                    x_A=x,
                    y_A=y,
                    z_A=z,
                    occupancy=occupancy,
                    beta=beta,
                    segid=segid,
                )
            )
    return records
