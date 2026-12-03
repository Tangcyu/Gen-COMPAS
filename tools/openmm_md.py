#!/usr/bin/env python3
"""Run isolated, parallel TMD -> unbiased OpenMM (+ NVIDIA cuPotential) workflows."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import glob
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import warnings

import numpy as np

from tools.colvars_eval import (
    ColvarsEvaluator,
    format_colvars_header,
    format_colvars_row,
    parse_colvars_file,
    parse_yaml_cvs,
    topology_atoms_from_openmm,
)
from tools.namd_parser import (
    NAMD_VEL_TO_NM_PER_PS,
    ParsedNamdConfig,
    parse_namd_config,
    parse_pdb_atoms,
    read_namd_bin,
    read_xsc,
    resolve_namd_asset_path,
    write_namd_bin,
    write_xsc,
)

KCAL_TO_KJ = 4.184
# 1 kcal / (mol * A^2) = 4.184 * 100 kJ / (mol * nm^2)
KCAL_A2_TO_KJ_NM2 = KCAL_TO_KJ * 100.0
TWO_POW_ONE_SIXTH = 2.0 ** (1.0 / 6.0)


@dataclass(frozen=True)
class OpenMMProtocol:
    """Protocol definition for one starting state (e.g. A, B, or M)."""

    name: str
    tmd_template: Optional[str] = None
    unbiased_template: Optional[str] = None
    coordinates: Optional[str] = None
    state_xml: Optional[str] = None
    velocities: Optional[str] = None
    box_xsc: Optional[str] = None
    tmd_output_prefix: Optional[str] = None
    unbiased_output_prefix: Optional[str] = None


@dataclass(frozen=True)
class OpenMMJob:
    """A prepared target/protocol OpenMM job directory."""

    name: str
    target: Optional[Path]
    protocol: OpenMMProtocol
    work_dir: Path
    spec_path: Path


# =========================================================
# === Validation & Path Utilities ===
# =========================================================


def _positive_int(value: Any, name: str) -> int:
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be at least 1, got {value!r}.")
    return result


def _configured_path(value: Any) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    return Path(expanded).resolve()


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _safe_name(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    if not result:
        raise ValueError(f"Cannot derive a safe OpenMM job name from {value!r}.")
    return result


def _is_rectangular_box(box_vectors_nm: Optional[np.ndarray], atol: float = 1e-4) -> bool:
    if box_vectors_nm is None:
        return False
    arr = np.asarray(box_vectors_nm, dtype=np.float64).reshape(3, 3)
    diag = np.diag(np.diag(arr))
    return bool(np.all(np.diag(arr) > 0.0) and np.allclose(arr - diag, 0.0, atol=atol))


# =========================================================
# === CHARMM Parameter Loader & LJ Folding (cuPotential) ===
# =========================================================


def _read_charmm_param_stop_at_return(params: Any, file_path: Path) -> None:
    """Read a CHARMM ``.prm`` or NAMD-stripped ``.str`` file, stopping at ``RETURN``/``STOP``.

    NAMD's CHARMM-GUI ``toppar`` bundles include files such as
    ``toppar_all36_na_rna_modified.str`` that contain CHARMM scripting commands
    (``goto``, ``label``) after ``END``/``RETURN``. Truncating at ``RETURN``
    matches NAMD/CHARMM parsing semantics cleanly.
    """
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines(keepends=True)
    truncated: List[str] = []
    did_truncate = False
    for line in lines:
        stripped = line.split("!", 1)[0].strip().upper()
        if stripped in ("RETURN", "STOP"):
            did_truncate = True
            break
        truncated.append(line)

    if not did_truncate:
        params.readParameterFile(str(file_path), permissive=True)
        return

    with tempfile.NamedTemporaryFile("w", suffix=".prm", delete=False, encoding="utf-8") as handle:
        handle.writelines(truncated)
        tmp_path = handle.name
    try:
        params.readParameterFile(tmp_path, permissive=True)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def load_charmm_parameters(psf: Any, param_files: Sequence[str | Path]) -> Any:
    """Load CHARMM ``.rtf``/``.prm``/``.str`` files into OpenMM's ``CharmmParameterSet``.

    Pre-populates atom types from the PSF so NAMD-style parameter files
    (which omit ``MASS``/``ATOMS`` sections or ``read para`` stream headers)
    load without errors.
    """
    import openmm.app as app
    from openmm.app.element import Element
    from openmm.app.internal.charmm._charmmfile import CharmmStreamFile
    from openmm.app.internal.charmm.topologyobjects import AtomType

    params = app.CharmmParameterSet()
    next_idx = 1
    for atom in psf.atom_list:
        atype_name = atom.attype
        if atype_name not in params.atom_types_str:
            elem = Element.getByMass(atom.mass)
            atomic_num = elem.atomic_number if elem is not None else 0
            atype = AtomType(
                name=atype_name,
                number=next_idx,
                mass=atom.mass,
                atomic_number=atomic_num,
            )
            params.atom_types_str[atype_name] = atype
            params.atom_types_int[next_idx] = atype
            params.atom_types_tuple[(atype_name, next_idx)] = atype
            next_idx += 1

    # Load RTF/TOP files first if any were supplied, then PRM/STR files in order.
    resolved_files = [Path(p) for p in param_files]
    rtf_files = [p for p in resolved_files if p.suffix.lower() in (".rtf", ".top")]
    other_files = [p for p in resolved_files if p.suffix.lower() not in (".rtf", ".top")]

    for rtf in rtf_files:
        params.readTopologyFile(str(rtf))

    for pf in other_files:
        if pf.suffix.lower() == ".str":
            text = pf.read_text(encoding="utf-8", errors="ignore")
            if re.search(r"^\s*read\s+(rtf|para)", text, flags=re.IGNORECASE | re.MULTILINE):
                sf = CharmmStreamFile(str(pf))
                title, section = sf.next_section()
                while title is not None and section is not None:
                    words = title.lower().split()
                    if len(words) > 1 and words[1] == "rtf":
                        params.readTopologyFile(section)
                    elif len(words) > 1 and words[1].startswith("para"):
                        params.readParameterFile(section, permissive=True)
                    title, section = sf.next_section()
            else:
                _read_charmm_param_stop_at_return(params, pf)
        else:
            _read_charmm_param_stop_at_return(params, pf)

    return params


def fold_charmm_lj_into_nonbonded(
    system: Any,
    psf: Any,
    params: Any,
    *,
    cutoff_nm: Optional[float],
    switch_distance_nm: Optional[float],
) -> Tuple[bool, int]:
    """Fold CHARMM standard Lorentz-Berthelot LJ into ``NonbondedForce`` + sparse NBFIX.

    When CHARMM parameter files contain any NBFIX entries, OpenMM's
    ``CharmmPsfFile.createSystem()`` places zero LJ (``epsilon=0``) into
    ``NonbondedForce`` and offloads *all* Lennard-Jones pairs (including every
    water molecule) into a full-system ``CustomNonbondedForce``. That doubles
    nonbonded neighbor-list work and prevents NVIDIA cuPotential from
    accelerating Lennard-Jones interactions.

    This routine restores the exact standard Lorentz-Berthelot LJ parameters
    into ``NonbondedForce`` (preserving 1-4 exceptions already stored there)
    and replaces the full-system ``CustomNonbondedForce`` with a sparse
    delta-NBFIX ``CustomNonbondedForce`` restricted via ``addInteractionGroup``
    exclusively to the atom-type pairs that actually have active NBFIX entries
    in the PSF.

    Returns ``(folded, num_active_nbfix_groups)``.
    """
    import openmm as mm

    nb = next((f for f in system.getForces() if isinstance(f, mm.NonbondedForce)), None)
    cnb_idx = next(
        (i for i, f in enumerate(system.getForces()) if isinstance(f, mm.CustomNonbondedForce)),
        None,
    )
    if nb is None or cnb_idx is None:
        return False, 0

    orig_cnb = system.getForce(cnb_idx)
    expr = orig_cnb.getEnergyFunction().replace(" ", "")
    if "acoef(" not in expr or "bcoef(" not in expr:
        # Unknown custom nonbonded force; leave untouched.
        return False, 0

    # Verify all PSF atom types are available in params.
    for atom in psf.atom_list:
        if atom.attype not in params.atom_types_str:
            return False, 0

    # 1. Populate standard Lorentz-Berthelot LJ parameters on NonbondedForce.
    for i, atom in enumerate(psf.atom_list):
        at = params.atom_types_str[atom.attype]
        q, _, _ = nb.getParticleParameters(i)
        eps_kj = abs(float(at.epsilon)) * KCAL_TO_KJ
        sig_nm = (2.0 * float(at.rmin) / TWO_POW_ONE_SIXTH) * 0.1
        nb.setParticleParameters(i, q, sig_nm, eps_kj)

    # 2. Identify active NBFIX atom-type pairs actually present in the PSF.
    type_to_indices: Dict[str, List[int]] = {}
    for i, atom in enumerate(psf.atom_list):
        type_to_indices.setdefault(atom.attype, []).append(i)

    active_nbfix: List[Tuple[str, str, float, float]] = []
    seen_pairs = set()
    for (t1, t2), (eps_kcal, rmin_ij_A) in params.nbfix_types.items():
        key = tuple(sorted((t1, t2)))
        if key in seen_pairs:
            continue
        if t1 in type_to_indices and t2 in type_to_indices:
            seen_pairs.add(key)
            eps_nb = abs(float(eps_kcal)) * KCAL_TO_KJ
            sig_nb = (float(rmin_ij_A) / TWO_POW_ONE_SIXTH) * 0.1
            active_nbfix.append((t1, t2, eps_nb, sig_nb))

    orig_method = orig_cnb.getNonbondedMethod()
    orig_cutoff = orig_cnb.getCutoffDistance()
    orig_use_switch = orig_cnb.getUseSwitchingFunction()
    orig_switch_dist = orig_cnb.getSwitchingDistance() if orig_use_switch else None

    # Copy exclusions relevant to NBFIX atoms before removing orig_cnb.
    nbfix_atom_set = {
        idx
        for t1, t2, _, _ in active_nbfix
        for idx in (type_to_indices[t1] + type_to_indices[t2])
    }
    nbfix_exclusions: List[Tuple[int, int]] = []
    if nbfix_atom_set:
        for k in range(orig_cnb.getNumExclusions()):
            p1, p2 = orig_cnb.getExclusionParticles(k)
            if p1 in nbfix_atom_set and p2 in nbfix_atom_set:
                nbfix_exclusions.append((p1, p2))

    system.removeForce(cnb_idx)

    eff_switch = switch_distance_nm
    if eff_switch is None and orig_use_switch and orig_switch_dist is not None:
        import openmm.unit as unit

        eff_switch = float(orig_switch_dist.value_in_unit(unit.nanometer))

    if eff_switch is not None and nb.getNonbondedMethod() != mm.NonbondedForce.NoCutoff:
        nb.setUseSwitchingFunction(True)
        nb.setSwitchingDistance(eff_switch)

    # 3. Add exact delta-NBFIX force restricted to active NBFIX atom-type pairs.
    if active_nbfix:
        nbfix_types = sorted({t for pair in active_nbfix for t in pair[:2]})
        t2id = {t: idx for idx, t in enumerate(nbfix_types)}
        m = len(nbfix_types)
        da = np.zeros((m, m), dtype=np.float64)
        db = np.zeros((m, m), dtype=np.float64)
        for t1, t2, eps_nb, sig_nb in active_nbfix:
            at1 = params.atom_types_str[t1]
            at2 = params.atom_types_str[t2]
            eps_lb = math.sqrt(abs(float(at1.epsilon)) * abs(float(at2.epsilon))) * KCAL_TO_KJ
            sig_lb = ((float(at1.rmin) + float(at2.rmin)) / TWO_POW_ONE_SIXTH) * 0.1
            i1, i2 = t2id[t1], t2id[t2]
            da[i1, i2] = da[i2, i1] = 4.0 * eps_nb * (sig_nb**12) - 4.0 * eps_lb * (sig_lb**12)
            db[i1, i2] = db[i2, i1] = 4.0 * eps_nb * (sig_nb**6) - 4.0 * eps_lb * (sig_lb**6)

        delta_cnb = mm.CustomNonbondedForce("da(t1,t2)/r^12 - db(t1,t2)/r^6")
        delta_cnb.addTabulatedFunction(
            "da", mm.Discrete2DFunction(m, m, da.ravel(order="F").tolist())
        )
        delta_cnb.addTabulatedFunction(
            "db", mm.Discrete2DFunction(m, m, db.ravel(order="F").tolist())
        )
        delta_cnb.addPerParticleParameter("t")
        for atom in psf.atom_list:
            delta_cnb.addParticle([t2id.get(atom.attype, 0)])
        delta_cnb.setNonbondedMethod(orig_method)
        if orig_method != mm.CustomNonbondedForce.NoCutoff:
            delta_cnb.setCutoffDistance(cutoff_nm if cutoff_nm is not None else orig_cutoff)
            if eff_switch is not None:
                delta_cnb.setUseSwitchingFunction(True)
                delta_cnb.setSwitchingDistance(eff_switch)
        delta_cnb.setUseLongRangeCorrection(False)
        for p1, p2 in nbfix_exclusions:
            delta_cnb.addExclusion(p1, p2)
        for t1, t2, _, _ in active_nbfix:
            delta_cnb.addInteractionGroup(type_to_indices[t1], type_to_indices[t2])
        system.addForce(delta_cnb)

    return True, len(active_nbfix)


# =========================================================
# === NVIDIA cuPotential Integration Layer ===
# =========================================================


def _import_cupotential() -> Tuple[Optional[Any], Optional[str]]:
    """Attempt to import and load ``nv_openmm_plugin``."""
    try:
        import nv_openmm_plugin as nv

        # Touch NonbondedForce to trigger _load() immediately so any loader error
        # surfaces here cleanly rather than deep inside Context creation.
        _ = nv.NonbondedForce
        return nv, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def configure_cupotential_and_integrator(
    system: Any,
    *,
    temperature_K: float,
    friction_per_ps: float,
    timestep_fs: float,
    barostat_type: str,
    pressure_bar: Optional[float],
    barostat_frequency: int,
    surface_tension_bar_nm: float,
    platform_name: str,
    box_vectors_nm: Optional[np.ndarray],
    cupotential_cfg: Mapping[str, Any],
    random_seed: Optional[int],
) -> Tuple[Any, bool, str]:
    """Attach thermostat, barostat, and (when eligible) NVIDIA cuPotential forces.

    Returns ``(integrator, cupotential_active, status_reason)``.
    """
    import openmm as mm
    import openmm.unit as unit

    want_cupo = bool(cupotential_cfg.get("enabled", True))
    allow_fallback = bool(cupotential_cfg.get("fallback_to_stock", True))
    com_freq = int(cupotential_cfg.get("com_frequency", 100))
    box_safety_override = cupotential_cfg.get("box_safety_factor")

    temp_q = temperature_K * unit.kelvin
    fric_q = friction_per_ps / unit.picosecond
    dt_q = timestep_fs * unit.femtosecond

    # Remove any existing barostats before adding the requested one so phases are clean.
    barostat_classes = (
        mm.MonteCarloBarostat,
        mm.MonteCarloAnisotropicBarostat,
        mm.MonteCarloMembraneBarostat,
    )
    for i in range(system.getNumForces() - 1, -1, -1):
        if isinstance(system.getForce(i), barostat_classes):
            system.removeForce(i)

    use_barostat = barostat_type != "none" and pressure_bar is not None and box_vectors_nm is not None

    # Check cuPotential eligibility.
    cupo_nv = None
    ineligible_reason: Optional[str] = None
    if not want_cupo:
        ineligible_reason = "disabled by config"
    elif platform_name.upper() != "CUDA":
        ineligible_reason = f"platform is {platform_name!r} (cuPotential requires CUDA)"
    elif not _is_rectangular_box(box_vectors_nm):
        ineligible_reason = "non-periodic or non-rectangular periodic box"
    else:
        nb_indices = [
            i for i, f in enumerate(system.getForces()) if isinstance(f, mm.NonbondedForce)
        ]
        if len(nb_indices) != 1:
            ineligible_reason = f"expected 1 stock NonbondedForce, found {len(nb_indices)}"
        else:
            nb = system.getForce(nb_indices[0])
            method = nb.getNonbondedMethod()
            if method not in (mm.NonbondedForce.PME, mm.NonbondedForce.CutoffPeriodic):
                ineligible_reason = f"NonbondedMethod {method} is not periodic PME/CutoffPeriodic"
            elif (
                nb.getNumParticleParameterOffsets() > 0
                or nb.getNumExceptionParameterOffsets() > 0
            ):
                ineligible_reason = "NonbondedForce has parameter offsets unsupported by cuPotential"
            else:
                cupo_nv, import_err = _import_cupotential()
                if cupo_nv is None:
                    ineligible_reason = f"nv_openmm_plugin unavailable ({import_err})"

    if ineligible_reason is not None:
        if want_cupo and not allow_fallback:
            raise RuntimeError(
                f"OpenMM.cupotential.enabled is true with fallback_to_stock=false, "
                f"but cuPotential cannot be used: {ineligible_reason}"
            )
        # Stock OpenMM path
        if use_barostat:
            _add_stock_barostat(
                system,
                barostat_type=barostat_type,
                pressure_bar=float(pressure_bar),
                temperature_K=temperature_K,
                frequency=barostat_frequency,
                surface_tension_bar_nm=surface_tension_bar_nm,
                random_seed=random_seed,
            )
        integrator = mm.LangevinMiddleIntegrator(temp_q, fric_q, dt_q)
        if random_seed is not None:
            integrator.setRandomNumberSeed(int(random_seed))
        return integrator, False, f"stock OpenMM ({ineligible_reason})"

    # cuPotential path.
    assert cupo_nv is not None
    nb_idx = next(i for i, f in enumerate(system.getForces()) if isinstance(f, mm.NonbondedForce))
    orig_nb = system.getForce(nb_idx)

    # Size cell-grid headroom explicitly when using stock membrane/anisotropic barostats
    # (nv.MonteCarloBarostat triggers DefaultNPTBoxSafety automatically, whereas
    # stock membrane/anisotropic barostats need an explicit safety factor).
    if box_safety_override is not None:
        nv_nb = cupo_nv.NonbondedForce(orig_nb, float(box_safety_override))
    elif use_barostat and barostat_type != "isotropic":
        nv_nb = cupo_nv.NonbondedForce(orig_nb, float(cupo_nv.NonbondedForce.DefaultNPTBoxSafety))
    else:
        nv_nb = cupo_nv.NonbondedForce(orig_nb)

    system.removeForce(nb_idx)
    system.addForce(nv_nb)

    # Remove stock CMMotionRemover so nv.LangevinMiddleIntegrator handles COM removal alone.
    for i in range(system.getNumForces() - 1, -1, -1):
        if isinstance(system.getForce(i), mm.CMMotionRemover):
            system.removeForce(i)

    barostat_desc = "NVT"
    if use_barostat:
        if barostat_type == "isotropic":
            baro = cupo_nv.MonteCarloBarostat(
                float(pressure_bar) * unit.bar,
                temp_q,
                int(barostat_frequency),
                int(random_seed) if random_seed is not None else 0,
            )
            system.addForce(baro)
            barostat_desc = "nv.MonteCarloBarostat"
        else:
            _add_stock_barostat(
                system,
                barostat_type=barostat_type,
                pressure_bar=float(pressure_bar),
                temperature_K=temperature_K,
                frequency=barostat_frequency,
                surface_tension_bar_nm=surface_tension_bar_nm,
                random_seed=random_seed,
            )
            barostat_desc = f"stock {barostat_type} barostat"

    integrator = cupo_nv.LangevinMiddleIntegrator(
        temp_q,
        fric_q,
        dt_q,
        comFrequency=com_freq,
        seed=int(random_seed) if random_seed is not None else 0,
    )
    return integrator, True, f"cuPotential active (nv.NonbondedForce + nv.LangevinMiddleIntegrator + {barostat_desc})"


def _add_stock_barostat(
    system: Any,
    *,
    barostat_type: str,
    pressure_bar: float,
    temperature_K: float,
    frequency: int,
    surface_tension_bar_nm: float,
    random_seed: Optional[int],
) -> None:
    import openmm as mm
    import openmm.unit as unit

    p_q = pressure_bar * unit.bar
    t_q = temperature_K * unit.kelvin
    freq = int(frequency)

    if barostat_type == "isotropic":
        baro = mm.MonteCarloBarostat(p_q, t_q, freq)
    elif barostat_type == "membrane":
        baro = mm.MonteCarloMembraneBarostat(
            p_q,
            surface_tension_bar_nm * unit.bar * unit.nanometer,
            t_q,
            mm.MonteCarloMembraneBarostat.XYIsotropic,
            mm.MonteCarloMembraneBarostat.ZFree,
            freq,
        )
    elif barostat_type == "membrane_constant_area":
        baro = mm.MonteCarloMembraneBarostat(
            p_q,
            surface_tension_bar_nm * unit.bar * unit.nanometer,
            t_q,
            mm.MonteCarloMembraneBarostat.XYFixed,
            mm.MonteCarloMembraneBarostat.ZFree,
            freq,
        )
    elif barostat_type == "anisotropic":
        baro = mm.MonteCarloAnisotropicBarostat(
            mm.Vec3(pressure_bar, pressure_bar, pressure_bar) * unit.bar,
            t_q,
            True,
            True,
            True,
            freq,
        )
    else:
        raise ValueError(f"Unsupported OpenMM barostat_type: {barostat_type!r}")

    if random_seed is not None:
        baro.setRandomNumberSeed(int(random_seed))
    system.addForce(baro)


# =========================================================
# === System, State, Target & Selection Loaders ===
# =========================================================


def _resolve_nonbonded_method(name: str, is_periodic: bool, use_pme: bool):
    import openmm.app as app

    norm = str(name).strip().lower()
    if norm == "auto":
        if is_periodic:
            return app.PME if use_pme else app.CutoffPeriodic
        return app.NoCutoff
    mapping = {
        "pme": app.PME,
        "cutoffperiodic": app.CutoffPeriodic,
        "cutoffnonperiodic": app.CutoffNonPeriodic,
        "nocutoff": app.NoCutoff,
        "ewald": app.Ewald,
    }
    if norm not in mapping:
        raise ValueError(f"Unknown OpenMM nonbonded_method: {name!r}")
    return mapping[norm]


def _resolve_constraints(name: str, namd_rigid_bonds: str):
    import openmm.app as app

    norm = str(name).strip().lower()
    if norm == "auto":
        rb = namd_rigid_bonds.strip().lower()
        if rb == "all":
            return app.HBonds, True
        if rb == "water":
            return None, True
        return None, False
    mapping = {
        "hbonds": app.HBonds,
        "allbonds": app.AllBonds,
        "hangles": app.HAngles,
        "none": None,
    }
    if norm not in mapping:
        raise ValueError(f"Unknown OpenMM constraints setting: {name!r}")
    return mapping[norm], True


def _resolve_barostat_type(
    override: str,
    *,
    piston_on: bool,
    flexible_cell: bool,
    constant_ratio: bool,
    constant_area: bool,
) -> str:
    norm = str(override).strip().lower()
    if norm != "auto":
        return norm
    if not piston_on:
        return "none"
    if not flexible_cell:
        return "isotropic"
    if constant_area:
        return "membrane_constant_area"
    if constant_ratio:
        return "membrane"
    return "anisotropic"


def _load_target_rmsd_mapping(
    target_pdb_path: Path,
    topology: Any,
    fallback_positions_nm: np.ndarray,
) -> Tuple[List[int], np.ndarray]:
    """Read target PDB occupancy=1 atoms and map them onto the full OpenMM system.

    Handles both full-system target PDBs and solute-only prefix PDBs generated
    by ``tools/occupancy.py`` (such as Trp-cage's 272-atom solute target vs
    7,369-atom solvated system).
    """
    records = parse_pdb_atoms(target_pdb_path)
    if not records:
        raise ValueError(f"Target PDB contains no ATOM records: {target_pdb_path}")

    sys_atoms = list(topology.atoms())
    n_sys = len(sys_atoms)
    n_rec = len(records)

    # When the target PDB has the exact atom count of the system, NAMD maps 1:1
    # by atom index (robust to PDB residue-name truncation or AMBER/CHARMM naming).
    # For solute-only prefix PDBs (e.g., Trp-cage 272 vs 7,369 atoms), check prefix match.
    # OpenMM's CharmmPsfFile renames CHARMM atoms to PDB conventions (HT1 -> H,
    # ILE CD -> CD1), so the prefix test compares residue name/number and element,
    # not atom names; NAMD itself maps TMDFile atoms by index.
    def _element_letter(name: str) -> str:
        stripped = name.strip().lstrip("0123456789")
        return stripped[:1].upper()

    def _sys_element(atom: Any) -> str:
        element = getattr(atom, "element", None)
        symbol = getattr(element, "symbol", None) if element is not None else None
        return (symbol or _element_letter(atom.name))[:1].upper()

    def _sys_resseq(atom: Any) -> Optional[int]:
        try:
            return int(atom.residue.id)
        except (TypeError, ValueError):
            return None

    direct_index_match = n_rec == n_sys or (
        n_rec < n_sys
        and all(
            records[i].resname[:3].upper() == sys_atoms[i].residue.name[:3].upper()
            and _sys_resseq(sys_atoms[i]) in (None, records[i].resseq)
            and _element_letter(records[i].name) == _sys_element(sys_atoms[i])
            for i in range(n_rec)
        )
    )

    ref_positions_nm = np.array(fallback_positions_nm, dtype=np.float64, copy=True)
    tmd_indices: List[int] = []

    if direct_index_match:
        for rec in records:
            if rec.occupancy > 0.0:
                tmd_indices.append(rec.index)
                ref_positions_nm[rec.index] = [
                    rec.x_A * 0.1,
                    rec.y_A * 0.1,
                    rec.z_A * 0.1,
                ]
    else:
        # Match selected occupancy > 0 atoms by (chain/segid, resseq, name) or (resseq, name).
        by_chain_res_name: Dict[Tuple[str, int, str], int] = {}
        by_res_name: Dict[Tuple[int, str], int] = {}
        for atom in sys_atoms:
            res = atom.residue
            try:
                rseq = int(res.id)
            except (TypeError, ValueError):
                rseq = res.index + 1
            cid = str(getattr(res.chain, "id", "") or "").strip()
            aname = atom.name.strip()
            by_chain_res_name.setdefault((cid, rseq, aname), atom.index)
            by_res_name.setdefault((rseq, aname), atom.index)

        for rec in records:
            if rec.occupancy <= 0.0:
                continue
            sys_idx = by_chain_res_name.get((rec.segid, rec.resseq, rec.name))
            if sys_idx is None:
                sys_idx = by_chain_res_name.get((rec.chain_id, rec.resseq, rec.name))
            if sys_idx is None:
                sys_idx = by_res_name.get((rec.resseq, rec.name))
            if sys_idx is None:
                raise ValueError(
                    f"Cannot map TMD target atom {rec.name} ({rec.resname} {rec.resseq}) "
                    f"in {target_pdb_path} to simulation topology ({n_sys} atoms)."
                )
            tmd_indices.append(sys_idx)
            ref_positions_nm[sys_idx] = [rec.x_A * 0.1, rec.y_A * 0.1, rec.z_A * 0.1]

    if not tmd_indices:
        raise ValueError(
            f"Target PDB {target_pdb_path} has no atoms with occupancy > 0 for TMD."
        )
    return tmd_indices, ref_positions_nm


def _load_dcd_selection_indices_from_pdb(pdb_path: Path, n_sys_atoms: int) -> List[int]:
    """Read NAMD ``dcdSelectionInputfile`` atom indices (``beta != 0``, fallback ``occupancy != 0``)."""
    records = parse_pdb_atoms(pdb_path)
    indices = [rec.index for rec in records if rec.beta != 0.0 and rec.index < n_sys_atoms]
    if not indices:
        indices = [rec.index for rec in records if rec.occupancy != 0.0 and rec.index < n_sys_atoms]
    if not indices:
        raise ValueError(
            f"DCD selection PDB {pdb_path} marked zero atoms (checked beta and occupancy)."
        )
    return indices


def _resolve_mdtraj_topology_for_selection(
    topology_path: Optional[Path],
    openmm_topology: Any,
) -> Any:
    import mdtraj as md

    if topology_path is not None and topology_path.is_file():
        suffix = topology_path.suffix.lower()
        if suffix == ".psf":
            return md.load_psf(str(topology_path))
        if suffix in (".prmtop", ".parm7"):
            return md.load_prmtop(str(topology_path))
        if suffix in (".pdb", ".cif", ".mmcif"):
            return md.load(str(topology_path)).topology
    return md.Topology.from_openmm(openmm_topology)


def _build_subset_openmm_topology(full_topology: Any, atom_subset: Sequence[int]) -> Any:
    """Create a lightweight OpenMM Topology with ``len(atom_subset)`` atoms for ``DCDFile``."""
    import openmm.app as app

    sub_top = app.Topology()
    vecs = full_topology.getPeriodicBoxVectors()
    if vecs is not None:
        sub_top.setPeriodicBoxVectors(vecs)
    atoms = list(full_topology.atoms())
    chain = sub_top.addChain()
    res = sub_top.addResidue("SOL", chain)
    for idx in atom_subset:
        a = atoms[int(idx)]
        sub_top.addAtom(a.name, a.element, res)
    return sub_top


def _build_system_and_initial_state(
    *,
    input_mode: str,
    phase_conf: Optional[ParsedNamdConfig],
    native_cfg: Mapping[str, Any],
    protocol_cfg: Mapping[str, Any],
    sim_cfg: Mapping[str, Any],
    cupo_cfg: Mapping[str, Any],
    work_dir: Path,
    template_dir: Optional[Path],
    is_continuation_from_tmd: bool,
    tmd_prefix: str,
) -> Dict[str, Any]:
    """Construct the OpenMM ``(topology, system, positions_nm, velocities_nm_ps, box_vectors_nm)``."""
    import openmm as mm
    import openmm.app as app
    import openmm.unit as unit

    search_dirs = [d for d in (work_dir, template_dir) if d is not None]
    topology_path: Optional[Path] = None
    psf_path: Optional[Path] = None
    psf_obj: Any = None
    charmm_params: Any = None

    positions_nm: Optional[np.ndarray] = None
    velocities_nm_ps: Optional[np.ndarray] = None
    box_vectors_nm: Optional[np.ndarray] = None

    # Default physics settings from NAMD template (if present), overridden by sim_cfg.
    cutoff_nm = (
        float(sim_cfg["nonbonded_cutoff_nm"])
        if sim_cfg.get("nonbonded_cutoff_nm") is not None
        else ((phase_conf.cutoff_A * 0.1) if phase_conf is not None else 1.2)
    )
    switch_nm: Optional[float]
    if sim_cfg.get("switch_distance_nm") is not None:
        switch_nm = float(sim_cfg["switch_distance_nm"])
    elif phase_conf is not None and phase_conf.switching and phase_conf.switchdist_A is not None:
        switch_nm = phase_conf.switchdist_A * 0.1
    else:
        switch_nm = None
    if switch_nm is not None and phase_conf is not None and phase_conf.vdw_force_switching:
        warnings.warn(
            "The NAMD template sets vdwForceSwitching on, but OpenMM switches the "
            "Lennard-Jones potential, not the force, between switchdist and cutoff. "
            "Results can differ from NAMD (CHARMM lipid properties are sensitive to this).",
            stacklevel=2,
        )

    ewald_tol = float(sim_cfg.get("ewald_error_tolerance", 5.0e-4))
    hmr_amu = sim_cfg.get("hydrogen_mass_amu")
    hydrogen_mass = float(hmr_amu) * unit.amu if hmr_amu is not None else None
    rigid_water_override = sim_cfg.get("rigid_water")

    # 1. Determine box vectors & starting coordinates/velocities first so we know
    #    whether the system is periodic BEFORE calling createSystem().
    if input_mode == "namd_templates":
        assert phase_conf is not None
        # Check periodic box sources in priority order:
        # (1) TMD continuation .xsc / .state.xml, (2) conf extendedSystem, (3) cellBasisVectors
        if is_continuation_from_tmd:
            tmd_state_xml = work_dir / f"{tmd_prefix}.state.xml"
            tmd_xsc = work_dir / f"{tmd_prefix}.xsc"
            tmd_coor = work_dir / f"{tmd_prefix}.coor"
            tmd_vel = work_dir / f"{tmd_prefix}.vel"
            if tmd_state_xml.is_file():
                state = mm.XmlSerializer.deserialize(tmd_state_xml.read_text(encoding="utf-8"))
                positions_nm = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
                want_reinit_vel = sim_cfg.get("reinitialize_velocities_for_unbiased")
                if want_reinit_vel is None:
                    # Honor NAMD template: if Unbiased.conf omits binVelocities, reinitialize.
                    want_reinit_vel = phase_conf.bin_velocities is None
                if not want_reinit_vel:
                    velocities_nm_ps = (
                        state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
                    )
                if phase_conf.pme or phase_conf.extended_system is not None or tmd_xsc.is_file():
                    vecs = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
                    if np.linalg.norm(vecs) > 0:
                        box_vectors_nm = np.asarray(vecs, dtype=np.float64)
            else:
                if tmd_coor.is_file():
                    positions_nm = read_namd_bin(tmd_coor) * 0.1
                if tmd_vel.is_file() and phase_conf.bin_velocities is not None:
                    velocities_nm_ps = read_namd_bin(tmd_vel) * NAMD_VEL_TO_NM_PER_PS
                if tmd_xsc.is_file():
                    vecs_A, _ = read_xsc(tmd_xsc)
                    box_vectors_nm = vecs_A * 0.1

        if box_vectors_nm is None:
            if phase_conf.extended_system is not None:
                xsc_path = resolve_namd_asset_path(phase_conf.extended_system, work_dir, search_dirs)
                vecs_A, _ = read_xsc(xsc_path)
                box_vectors_nm = vecs_A * 0.1
            elif phase_conf.cell_basis_vectors is not None:
                box_vectors_nm = np.asarray(phase_conf.cell_basis_vectors, dtype=np.float64) * 0.1

        if positions_nm is None:
            if phase_conf.bin_coordinates is not None:
                coor_path = resolve_namd_asset_path(phase_conf.bin_coordinates, work_dir, search_dirs)
                positions_nm = read_namd_bin(coor_path) * 0.1
            elif phase_conf.coordinates is not None:
                pdb_path = resolve_namd_asset_path(phase_conf.coordinates, work_dir, search_dirs)
                pdb_obj = app.PDBFile(str(pdb_path))
                positions_nm = pdb_obj.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
                if box_vectors_nm is None and pdb_obj.topology.getPeriodicBoxVectors() is not None:
                    vecs = pdb_obj.topology.getPeriodicBoxVectors()
                    box_vectors_nm = np.array(
                        [[v.x, v.y, v.z] for v in vecs.value_in_unit(unit.nanometer)],
                        dtype=np.float64,
                    )
            else:
                raise ValueError(f"NAMD config {phase_conf.source_path} defines no coordinates/binCoordinates.")

        if velocities_nm_ps is None and not is_continuation_from_tmd and phase_conf.bin_velocities is not None:
            vel_path = resolve_namd_asset_path(phase_conf.bin_velocities, work_dir, search_dirs)
            velocities_nm_ps = read_namd_bin(vel_path) * NAMD_VEL_TO_NM_PER_PS

        is_periodic = box_vectors_nm is not None
        nb_method = _resolve_nonbonded_method(
            str(sim_cfg.get("nonbonded_method", "auto")),
            is_periodic=is_periodic,
            use_pme=phase_conf.pme,
        )
        constraints, rigid_water_from_conf = _resolve_constraints(
            str(sim_cfg.get("constraints", "auto")), phase_conf.rigid_bonds
        )
        rigid_water = (
            bool(rigid_water_override)
            if rigid_water_override is not None and str(sim_cfg.get("constraints", "auto")).lower() != "auto"
            else rigid_water_from_conf
        )

        # Build OpenMM System from CHARMM PSF or AMBER parm7
        if phase_conf.amber or phase_conf.parmfile is not None:
            if phase_conf.parmfile is None:
                raise ValueError(f"AMBER NAMD config {phase_conf.source_path} is missing parmfile.")
            prmtop_path = resolve_namd_asset_path(phase_conf.parmfile, work_dir, search_dirs)
            topology_path = prmtop_path
            prmtop = app.AmberPrmtopFile(str(prmtop_path))
            topology = prmtop.topology
            create_kwargs: Dict[str, Any] = {
                "nonbondedMethod": nb_method,
                "constraints": constraints,
                "rigidWater": rigid_water,
                "ewaldErrorTolerance": ewald_tol,
            }
            if nb_method != app.NoCutoff:
                create_kwargs["nonbondedCutoff"] = cutoff_nm * unit.nanometer
            if hydrogen_mass is not None:
                create_kwargs["hydrogenMass"] = hydrogen_mass
            system = prmtop.createSystem(**create_kwargs)
        else:
            if phase_conf.structure is None:
                raise ValueError(f"CHARMM NAMD config {phase_conf.source_path} is missing structure (.psf).")
            psf_path = resolve_namd_asset_path(phase_conf.structure, work_dir, search_dirs)
            topology_path = psf_path
            psf_obj = app.CharmmPsfFile(str(psf_path))
            if box_vectors_nm is not None:
                psf_obj.setBox(
                    float(box_vectors_nm[0, 0]) * unit.nanometer,
                    float(box_vectors_nm[1, 1]) * unit.nanometer,
                    float(box_vectors_nm[2, 2]) * unit.nanometer,
                )
            resolved_prms = [
                resolve_namd_asset_path(p, work_dir, search_dirs)
                for p in phase_conf.parameters
            ]
            if not resolved_prms:
                raise ValueError(f"CHARMM NAMD config {phase_conf.source_path} lists no parameter files.")
            charmm_params = load_charmm_parameters(psf_obj, resolved_prms)
            topology = psf_obj.topology
            create_kwargs = {
                "nonbondedMethod": nb_method,
                "constraints": constraints,
                "rigidWater": rigid_water,
                "ewaldErrorTolerance": ewald_tol,
            }
            if nb_method != app.NoCutoff:
                create_kwargs["nonbondedCutoff"] = cutoff_nm * unit.nanometer
                if switch_nm is not None:
                    create_kwargs["switchDistance"] = switch_nm * unit.nanometer
            if hydrogen_mass is not None:
                create_kwargs["hydrogenMass"] = hydrogen_mass
            system = psf_obj.createSystem(charmm_params, **create_kwargs)

    elif input_mode == "native":
        system_type = str(native_cfg.get("system_type", "forcefield")).strip().lower()
        top_raw = native_cfg.get("topology")
        if not top_raw:
            raise ValueError("OpenMM.native.topology is required when input_mode is 'native'.")
        topology_path = resolve_namd_asset_path(str(top_raw), work_dir, search_dirs)

        # Load state/coordinates/box first
        if is_continuation_from_tmd:
            tmd_state_xml = work_dir / f"{tmd_prefix}.state.xml"
            if tmd_state_xml.is_file():
                state = mm.XmlSerializer.deserialize(tmd_state_xml.read_text(encoding="utf-8"))
                positions_nm = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
                if not bool(sim_cfg.get("reinitialize_velocities_for_unbiased", False)):
                    velocities_nm_ps = (
                        state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
                    )
                vecs = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
                if np.linalg.norm(vecs) > 0:
                    box_vectors_nm = np.asarray(vecs, dtype=np.float64)

        state_xml_raw = protocol_cfg.get("state_xml")
        if positions_nm is None and state_xml_raw:
            s_path = resolve_namd_asset_path(str(state_xml_raw), work_dir, search_dirs)
            state = mm.XmlSerializer.deserialize(s_path.read_text(encoding="utf-8"))
            positions_nm = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
            try:
                velocities_nm_ps = (
                    state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
                )
            except Exception:
                velocities_nm_ps = None
            vecs = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
            if np.linalg.norm(vecs) > 0:
                box_vectors_nm = np.asarray(vecs, dtype=np.float64)

        coord_raw = protocol_cfg.get("coordinates") or top_raw
        coord_path = resolve_namd_asset_path(str(coord_raw), work_dir, search_dirs)
        if positions_nm is None:
            csuf = coord_path.suffix.lower()
            if csuf in (".pdb", ".ent"):
                pdb_obj = app.PDBFile(str(coord_path))
                positions_nm = pdb_obj.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
                if box_vectors_nm is None and pdb_obj.topology.getPeriodicBoxVectors() is not None:
                    vecs = pdb_obj.topology.getPeriodicBoxVectors()
                    box_vectors_nm = np.array(
                        [[v.x, v.y, v.z] for v in vecs.value_in_unit(unit.nanometer)],
                        dtype=np.float64,
                    )
            elif csuf in (".cif", ".mmcif"):
                cif_obj = app.PDBxFile(str(coord_path))
                positions_nm = cif_obj.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
                if box_vectors_nm is None and cif_obj.topology.getPeriodicBoxVectors() is not None:
                    vecs = cif_obj.topology.getPeriodicBoxVectors()
                    box_vectors_nm = np.array(
                        [[v.x, v.y, v.z] for v in vecs.value_in_unit(unit.nanometer)],
                        dtype=np.float64,
                    )
            elif csuf in (".inpcrd", ".rst7", ".rst"):
                inpcrd = app.AmberInpcrdFile(str(coord_path))
                positions_nm = inpcrd.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
                if box_vectors_nm is None and inpcrd.boxVectors is not None:
                    vecs = inpcrd.boxVectors.value_in_unit(unit.nanometer)
                    box_vectors_nm = np.array([[v.x, v.y, v.z] for v in vecs], dtype=np.float64)
            elif csuf == ".coor":
                positions_nm = read_namd_bin(coord_path) * 0.1
            else:
                raise ValueError(f"Unsupported native coordinate format: {coord_path}")

        if box_vectors_nm is None and protocol_cfg.get("box_xsc"):
            xsc_path = resolve_namd_asset_path(str(protocol_cfg["box_xsc"]), work_dir, search_dirs)
            vecs_A, _ = read_xsc(xsc_path)
            box_vectors_nm = vecs_A * 0.1

        if velocities_nm_ps is None and not is_continuation_from_tmd and protocol_cfg.get("velocities"):
            vel_path = resolve_namd_asset_path(str(protocol_cfg["velocities"]), work_dir, search_dirs)
            velocities_nm_ps = read_namd_bin(vel_path) * NAMD_VEL_TO_NM_PER_PS

        is_periodic = box_vectors_nm is not None
        nb_method = _resolve_nonbonded_method(
            str(sim_cfg.get("nonbonded_method", "auto")),
            is_periodic=is_periodic,
            use_pme=is_periodic,
        )
        constraints, default_rigid_water = _resolve_constraints(
            str(sim_cfg.get("constraints", "HBonds")), "all"
        )
        rigid_water = bool(rigid_water_override) if rigid_water_override is not None else default_rigid_water

        if system_type == "xml":
            sys_xml_raw = native_cfg.get("system_xml")
            if not sys_xml_raw:
                raise ValueError("OpenMM.native.system_xml is required when system_type == 'xml'.")
            sys_xml_path = resolve_namd_asset_path(str(sys_xml_raw), work_dir, search_dirs)
            system = mm.XmlSerializer.deserialize(sys_xml_path.read_text(encoding="utf-8"))
            tsuf = topology_path.suffix.lower()
            if tsuf == ".psf":
                psf_path = topology_path
                topology = app.CharmmPsfFile(str(topology_path)).topology
            elif tsuf in (".prmtop", ".parm7"):
                topology = app.AmberPrmtopFile(str(topology_path)).topology
            elif tsuf in (".cif", ".mmcif"):
                topology = app.PDBxFile(str(topology_path)).topology
            else:
                topology = app.PDBFile(str(topology_path)).topology
            if box_vectors_nm is None and system.usesPeriodicBoundaryConditions():
                vecs = system.getDefaultPeriodicBoxVectors()
                box_vectors_nm = np.array(
                    [[v.x, v.y, v.z] for v in vecs.value_in_unit(unit.nanometer)],
                    dtype=np.float64,
                )
        elif system_type == "forcefield":
            ff_files = native_cfg.get("forcefield_files") or ["amber14-all.xml", "amber14/tip3p.xml"]
            resolved_ff: List[str] = []
            for ff in ff_files:
                try:
                    resolved_ff.append(str(resolve_namd_asset_path(str(ff), work_dir, search_dirs)))
                except FileNotFoundError:
                    # Built-in OpenMM forcefield XML name (e.g. "amber14-all.xml")
                    resolved_ff.append(str(ff))
            forcefield = app.ForceField(*resolved_ff)
            if topology_path.suffix.lower() in (".cif", ".mmcif"):
                top_file = app.PDBxFile(str(topology_path))
            else:
                top_file = app.PDBFile(str(topology_path))
            topology = top_file.topology
            if box_vectors_nm is not None and topology.getPeriodicBoxVectors() is None:
                topology.setPeriodicBoxVectors(
                    (
                        mm.Vec3(*box_vectors_nm[0]) * unit.nanometer,
                        mm.Vec3(*box_vectors_nm[1]) * unit.nanometer,
                        mm.Vec3(*box_vectors_nm[2]) * unit.nanometer,
                    )
                )
            create_kwargs = {
                "nonbondedMethod": nb_method,
                "constraints": constraints,
                "rigidWater": rigid_water,
                "ewaldErrorTolerance": ewald_tol,
            }
            if nb_method != app.NoCutoff:
                create_kwargs["nonbondedCutoff"] = cutoff_nm * unit.nanometer
                if switch_nm is not None:
                    create_kwargs["switchDistance"] = switch_nm * unit.nanometer
            if hydrogen_mass is not None:
                create_kwargs["hydrogenMass"] = hydrogen_mass
            system = forcefield.createSystem(topology, **create_kwargs)
        elif system_type == "charmm":
            psf_path = topology_path
            psf_obj = app.CharmmPsfFile(str(psf_path))
            if box_vectors_nm is not None:
                psf_obj.setBox(
                    float(box_vectors_nm[0, 0]) * unit.nanometer,
                    float(box_vectors_nm[1, 1]) * unit.nanometer,
                    float(box_vectors_nm[2, 2]) * unit.nanometer,
                )
            raw_prms = native_cfg.get("charmm_parameters") or []
            resolved_prms = _expand_param_patterns(raw_prms, work_dir, search_dirs)
            if not resolved_prms:
                raise ValueError("OpenMM.native.charmm_parameters must list CHARMM .prm/.str files.")
            charmm_params = load_charmm_parameters(psf_obj, resolved_prms)
            topology = psf_obj.topology
            create_kwargs = {
                "nonbondedMethod": nb_method,
                "constraints": constraints,
                "rigidWater": rigid_water,
                "ewaldErrorTolerance": ewald_tol,
            }
            if nb_method != app.NoCutoff:
                create_kwargs["nonbondedCutoff"] = cutoff_nm * unit.nanometer
                if switch_nm is not None:
                    create_kwargs["switchDistance"] = switch_nm * unit.nanometer
            if hydrogen_mass is not None:
                create_kwargs["hydrogenMass"] = hydrogen_mass
            system = psf_obj.createSystem(charmm_params, **create_kwargs)
        elif system_type == "amber":
            prmtop = app.AmberPrmtopFile(str(topology_path))
            topology = prmtop.topology
            create_kwargs = {
                "nonbondedMethod": nb_method,
                "constraints": constraints,
                "rigidWater": rigid_water,
                "ewaldErrorTolerance": ewald_tol,
            }
            if nb_method != app.NoCutoff:
                create_kwargs["nonbondedCutoff"] = cutoff_nm * unit.nanometer
            if hydrogen_mass is not None:
                create_kwargs["hydrogenMass"] = hydrogen_mass
            system = prmtop.createSystem(**create_kwargs)
        else:
            raise ValueError(f"Unsupported OpenMM.native.system_type: {system_type!r}")
    else:
        raise ValueError(f"Unsupported OpenMM.input_mode: {input_mode!r}")

    # Optional explicit dispersion correction override.
    disp_override = sim_cfg.get("dispersion_correction")
    if disp_override is not None:
        for f in system.getForces():
            if isinstance(f, mm.NonbondedForce):
                f.setUseDispersionCorrection(bool(disp_override))

    # Fold CHARMM LJ from full-system CustomNonbondedForce into NonbondedForce + sparse NBFIX.
    lj_folded = False
    nbfix_groups = 0
    if (
        psf_obj is not None
        and charmm_params is not None
        and bool(cupo_cfg.get("fold_charmm_lj", True))
    ):
        lj_folded, nbfix_groups = fold_charmm_lj_into_nonbonded(
            system,
            psf_obj,
            charmm_params,
            cutoff_nm=cutoff_nm,
            switch_distance_nm=switch_nm,
        )

    return {
        "topology": topology,
        "topology_path": topology_path,
        "psf_path": psf_path,
        "system": system,
        "positions_nm": positions_nm,
        "velocities_nm_ps": velocities_nm_ps,
        "box_vectors_nm": box_vectors_nm,
        "lj_folded": lj_folded,
        "nbfix_groups": nbfix_groups,
    }


def _expand_param_patterns(
    patterns: Sequence[str],
    work_dir: Path,
    search_dirs: Sequence[Path],
) -> List[Path]:
    resolved: List[Path] = []
    for item in patterns:
        raw = str(item)
        if any(ch in raw for ch in "*?[]"):
            base = Path(raw)
            matches = sorted(glob.glob(str(base if base.is_absolute() else work_dir / raw)))
            resolved.extend(Path(m).resolve() for m in matches if Path(m).is_file())
        else:
            resolved.append(resolve_namd_asset_path(raw, work_dir, search_dirs))
    return resolved


# =========================================================
# === High-Throughput Phase Execution (TMD & Unbiased) ===
# =========================================================


def _build_platform(platform_cfg: Mapping[str, Any], device_mode: str, device: Optional[str], threads: int):
    import openmm as mm

    if device_mode == "cpu":
        req_name = str(platform_cfg.get("name", "CPU"))
        plat_name = req_name if req_name in ("CPU", "Reference") else "CPU"
        plat = mm.Platform.getPlatformByName(plat_name)
        props: Dict[str, str] = {}
        if plat_name == "CPU":
            props["Threads"] = str(threads)
        return plat, plat_name, props

    plat_name = str(platform_cfg.get("name", "CUDA"))
    plat = mm.Platform.getPlatformByName(plat_name)
    props = {}
    if plat_name in ("CUDA", "OpenCL"):
        props["Precision"] = str(platform_cfg.get("precision", "mixed"))
        if device is not None and str(device) != "":
            props["DeviceIndex"] = str(device)
        if plat_name == "CUDA" and bool(platform_cfg.get("deterministic_forces", False)):
            props["DeterministicForces"] = "true"
    elif plat_name == "CPU":
        props["Threads"] = str(threads)
    return plat, plat_name, props


def _resolve_colvars_evaluator(
    *,
    input_mode: str,
    phase_conf: Optional[ParsedNamdConfig],
    native_cfg: Mapping[str, Any],
    sim_cfg: Mapping[str, Any],
    topology: Any,
    topology_path: Optional[Path],
    psf_path: Optional[Path],
    system: Any,
    work_dir: Path,
    template_dir: Optional[Path],
    default_freq: int,
) -> Tuple[Optional[ColvarsEvaluator], int]:
    search_dirs = [d for d in (work_dir, template_dir) if d is not None]
    colvars_file_raw: Optional[str] = None
    if native_cfg.get("colvars_file"):
        colvars_file_raw = str(native_cfg["colvars_file"])
    elif input_mode == "namd_templates" and phase_conf is not None and phase_conf.colvars and phase_conf.colvars_config:
        colvars_file_raw = phase_conf.colvars_config

    yaml_cvs = native_cfg.get("cvs") or []
    if not colvars_file_raw and not yaml_cvs:
        return None, default_freq

    atoms = topology_atoms_from_openmm(topology, system=system, psf_path=psf_path)
    if yaml_cvs:
        md_top = _resolve_mdtraj_topology_for_selection(topology_path, topology)
        spec = parse_yaml_cvs(
            yaml_cvs,
            atoms,
            mdtraj_topology=md_top,
            traj_frequency=default_freq,
            work_dir=work_dir,
            search_dirs=search_dirs,
        )
    else:
        assert colvars_file_raw is not None
        cv_path = resolve_namd_asset_path(colvars_file_raw, work_dir, search_dirs)
        spec = parse_colvars_file(cv_path, atoms, work_dir=work_dir, search_dirs=search_dirs)

    if not spec.colvars:
        return None, default_freq

    freq_override = sim_cfg.get("colvars_freq")
    freq = int(freq_override) if freq_override is not None else int(spec.traj_frequency or default_freq)
    return ColvarsEvaluator(spec, atoms), max(1, freq)


def _run_single_phase(
    *,
    phase: str,  # "tmd" or "unbiased"
    job_spec: Mapping[str, Any],
    log_handle: Any,
) -> Dict[str, Any]:
    """Execute one TMD or Unbiased MD phase in OpenMM (+ cuPotential)."""
    import openmm as mm
    import openmm.app as app
    import openmm.unit as unit

    work_dir = Path(job_spec["work_dir"]).resolve()
    template_dir = Path(job_spec["template_dir"]).resolve() if job_spec.get("template_dir") else None
    input_mode = str(job_spec["input_mode"])
    protocol_cfg = job_spec["protocol"]
    sim_cfg = job_spec["simulation"]
    cupo_cfg = job_spec["cupotential"]
    platform_cfg = job_spec["platform"]
    native_cfg = job_spec["native"]
    device_mode = str(job_spec["device_mode"])
    device = job_spec.get("device")
    threads = int(job_spec.get("threads", 1))
    run_tmd_before = bool(job_spec.get("run_tmd", True))

    phase_conf: Optional[ParsedNamdConfig] = None
    if input_mode == "namd_templates":
        conf_name = protocol_cfg["tmd_template"] if phase == "tmd" else protocol_cfg["unbiased_template"]
        conf_path = (work_dir / conf_name).resolve()
        phase_conf = parse_namd_config(conf_path)

    # Determine output prefixes
    tmd_prefix = (
        phase_conf.output_name
        if (phase == "tmd" and phase_conf is not None)
        else (
            parse_namd_config((work_dir / protocol_cfg["tmd_template"]).resolve()).output_name
            if (input_mode == "namd_templates" and protocol_cfg.get("tmd_template") and (work_dir / protocol_cfg["tmd_template"]).is_file())
            else str(protocol_cfg.get("tmd_output_prefix") or f"TMD.{protocol_cfg['name']}")
        )
    )
    if phase == "tmd":
        output_prefix = tmd_prefix
    else:
        output_prefix = (
            phase_conf.output_name
            if phase_conf is not None
            else str(protocol_cfg.get("unbiased_output_prefix") or f"Unbiased.{protocol_cfg['name']}")
        )

    is_continuation = phase == "unbiased" and run_tmd_before
    built = _build_system_and_initial_state(
        input_mode=input_mode,
        phase_conf=phase_conf,
        native_cfg=native_cfg,
        protocol_cfg=protocol_cfg,
        sim_cfg=sim_cfg,
        cupo_cfg=cupo_cfg,
        work_dir=work_dir,
        template_dir=template_dir,
        is_continuation_from_tmd=is_continuation,
        tmd_prefix=tmd_prefix,
    )

    topology = built["topology"]
    topology_path = built["topology_path"]
    psf_path = built["psf_path"]
    system = built["system"]
    positions_nm = built["positions_nm"]
    velocities_nm_ps = built["velocities_nm_ps"]
    box_vectors_nm = built["box_vectors_nm"]

    # Resolve run parameters
    timestep_fs = (
        float(sim_cfg["timestep_fs"])
        if sim_cfg.get("timestep_fs") is not None
        else (phase_conf.timestep_fs if phase_conf is not None else 2.0)
    )
    temperature_K = (
        float(sim_cfg["temperature_K"])
        if sim_cfg.get("temperature_K") is not None
        else (phase_conf.effective_temperature_K if phase_conf is not None else 300.0)
    )
    friction_per_ps = (
        float(sim_cfg["friction_per_ps"])
        if sim_cfg.get("friction_per_ps") is not None
        else (phase_conf.langevin_damping_per_ps if phase_conf is not None else 1.0)
    )

    if sim_cfg.get("pressure_bar") is not None:
        pressure_bar: Optional[float] = float(sim_cfg["pressure_bar"])
    elif phase_conf is not None and phase_conf.langevin_piston:
        pressure_bar = phase_conf.langevin_piston_target_bar
    else:
        pressure_bar = None

    barostat_type = _resolve_barostat_type(
        str(sim_cfg.get("barostat_type", "auto")),
        piston_on=(pressure_bar is not None),
        flexible_cell=(phase_conf.use_flexible_cell if phase_conf is not None else False),
        constant_ratio=(phase_conf.use_constant_ratio if phase_conf is not None else False),
        constant_area=(phase_conf.use_constant_area if phase_conf is not None else False),
    )
    barostat_frequency = int(sim_cfg.get("barostat_frequency", 25))
    surface_tension_bar_nm = float(sim_cfg.get("surface_tension_bar_nm", 0.0))

    if phase == "tmd":
        default_steps = (
            (phase_conf.tmd_last_step or phase_conf.run_steps) if phase_conf is not None else 50000
        )
        n_steps = int(sim_cfg["tmd_steps"]) if sim_cfg.get("tmd_steps") is not None else int(default_steps)
        default_dcd_freq = phase_conf.dcd_freq if phase_conf is not None else 500
        dcd_freq = (
            int(sim_cfg["tmd_dcd_freq"])
            if sim_cfg.get("tmd_dcd_freq") is not None
            else int(default_dcd_freq)
        )
    else:
        default_steps = phase_conf.run_steps if phase_conf is not None else 500000
        n_steps = (
            int(sim_cfg["unbiased_steps"])
            if sim_cfg.get("unbiased_steps") is not None
            else int(default_steps)
        )
        default_dcd_freq = phase_conf.dcd_freq if phase_conf is not None else 500
        dcd_freq = (
            int(sim_cfg["unbiased_dcd_freq"])
            if sim_cfg.get("unbiased_dcd_freq") is not None
            else int(default_dcd_freq)
        )

    if n_steps < 1:
        raise ValueError(f"OpenMM {phase} step count must be >= 1, got {n_steps}.")
    dcd_freq = max(0, dcd_freq)

    # Set up TMD force before Context creation when phase == "tmd"
    tmd_cv_force: Optional[Any] = None
    tmd_atom_indices: List[int] = []
    tmd_k_kcal = float(job_spec["tmd_force_constant"])
    tmd_k_mode = str(job_spec.get("tmd_force_constant_mode", "per_atom")).lower()
    tmd_update_interval = max(1, int(job_spec.get("tmd_update_interval", 50)))
    tmd_final_rmsd_nm = (
        float(sim_cfg["tmd_final_rmsd_A"]) * 0.1
        if sim_cfg.get("tmd_final_rmsd_A") is not None
        else ((phase_conf.tmd_final_rmsd_A * 0.1) if phase_conf is not None else 0.0)
    )

    if phase == "tmd":
        target_filename = str(job_spec.get("target_filename", "output.pdb"))
        target_pdb_path = (work_dir / target_filename).resolve()
        if not target_pdb_path.is_file():
            raise FileNotFoundError(f"TMD target PDB not found in job directory: {target_pdb_path}")
        tmd_atom_indices, ref_positions_nm = _load_target_rmsd_mapping(
            target_pdb_path, topology, positions_nm
        )
        ref_vec3 = [mm.Vec3(float(r[0]), float(r[1]), float(r[2])) * unit.nanometer for r in ref_positions_nm]
        rmsd_force = mm.RMSDForce(ref_vec3, tmd_atom_indices)
        k_kj_nm2 = tmd_k_kcal * KCAL_A2_TO_KJ_NM2
        if tmd_k_mode == "per_atom":
            k_kj_nm2 /= float(len(tmd_atom_indices))
        elif tmd_k_mode != "total":
            raise ValueError(
                f"OpenMM.tmd_force_constant_mode must be 'per_atom' or 'total', got {tmd_k_mode!r}."
            )
        tmd_cv_force = mm.CustomCVForce("0.5 * k_tmd * (rmsd - target_rmsd)^2")
        tmd_cv_force.addCollectiveVariable("rmsd", rmsd_force)
        tmd_cv_force.addGlobalParameter("k_tmd", float(k_kj_nm2))
        tmd_cv_force.addGlobalParameter("target_rmsd", 0.0)
        system.addForce(tmd_cv_force)

    # Resolve platform & cuPotential acceleration
    plat, plat_name, plat_props = _build_platform(platform_cfg, device_mode, device, threads)
    base_seed = sim_cfg.get("random_seed")
    phase_seed = (
        int(base_seed) + int(job_spec.get("job_index", 0)) * 100 + (0 if phase == "tmd" else 1)
        if base_seed is not None
        else None
    )

    integrator, cupo_active, cupo_status = configure_cupotential_and_integrator(
        system,
        temperature_K=temperature_K,
        friction_per_ps=friction_per_ps,
        timestep_fs=timestep_fs,
        barostat_type=barostat_type,
        pressure_bar=pressure_bar,
        barostat_frequency=barostat_frequency,
        surface_tension_bar_nm=surface_tension_bar_nm,
        platform_name=plat_name,
        box_vectors_nm=box_vectors_nm,
        cupotential_cfg=cupo_cfg,
        random_seed=phase_seed,
    )

    # Build OpenMM Context
    context = mm.Context(system, integrator, plat, plat_props)
    if box_vectors_nm is not None:
        context.setPeriodicBoxVectors(
            mm.Vec3(*box_vectors_nm[0]) * unit.nanometer,
            mm.Vec3(*box_vectors_nm[1]) * unit.nanometer,
            mm.Vec3(*box_vectors_nm[2]) * unit.nanometer,
        )
    context.setPositions(positions_nm * unit.nanometer)
    if tmd_cv_force is not None:
        # Hold the TMD restraint at the starting RMSD while minimizing: with the
        # placeholder target_rmsd = 0 the minimizer would pull the structure onto
        # the target before the TMD ramp starts.
        context.setParameter(
            "target_rmsd", float(tmd_cv_force.getCollectiveVariableValues(context)[0])
        )

    # Optional energy minimization
    minimize_steps = (
        (phase_conf.minimize_steps if phase_conf is not None else 0)
        + (1000 if (phase == "tmd" and bool(sim_cfg.get("minimize_before_tmd", False))) else 0)
    )
    if minimize_steps > 0:
        log_handle.write(f"# Minimizing energy (maxIterations={minimize_steps})...\n")
        log_handle.flush()
        mm.LocalEnergyMinimizer.minimize(context, maxIterations=minimize_steps)

    if velocities_nm_ps is not None:
        context.setVelocities(velocities_nm_ps * unit.nanometer / unit.picosecond)
    else:
        if phase_seed is not None:
            context.setVelocitiesToTemperature(temperature_K * unit.kelvin, int(phase_seed))
        else:
            context.setVelocitiesToTemperature(temperature_K * unit.kelvin)

    # Prepare DCD writers (main + optional solute-only subset DCDs)
    step_size_q = timestep_fs * unit.femtosecond
    main_dcd_fh = None
    main_dcd_writer = None
    if dcd_freq > 0:
        main_dcd_path = work_dir / f"{output_prefix}.dcd"
        main_dcd_fh = main_dcd_path.open("wb")
        main_dcd_writer = app.DCDFile(
            main_dcd_fh, topology, step_size_q, dcd_freq, dcd_freq, append=False
        )

    subset_writers: List[Tuple[int, np.ndarray, Any, Any]] = []
    template_subset_paths: Dict[Path, Tuple[int, np.ndarray]] = {}
    # (a) NAMD dcdSelection specs from .conf (typically in Unbiased.*.conf)
    if phase_conf is not None and phase_conf.dcd_selection_enabled:
        search_dirs = [d for d in (work_dir, template_dir) if d is not None]
        for spec in phase_conf.dcd_selections.values():
            if not spec.input_file or not spec.output_file:
                continue
            sub_freq = int(spec.freq or dcd_freq)
            if sub_freq <= 0:
                continue
            sel_pdb = resolve_namd_asset_path(spec.input_file, work_dir, search_dirs)
            sub_idx = np.asarray(
                _load_dcd_selection_indices_from_pdb(sel_pdb, system.getNumParticles()),
                dtype=np.int64,
            )
            sub_top = _build_subset_openmm_topology(topology, sub_idx)
            sub_path = (work_dir / spec.output_file).resolve()
            sub_path.parent.mkdir(parents=True, exist_ok=True)
            sfh = sub_path.open("wb")
            swriter = app.DCDFile(sfh, sub_top, step_size_q, sub_freq, sub_freq, append=False)
            subset_writers.append((sub_freq, sub_idx, sfh, swriter))
            template_subset_paths[sub_path] = (sub_freq, sub_idx)

    # (b) YAML OpenMM.simulation.dcd_selection (e.g. solute-only, heavy-atom DCDs)
    yaml_dcd_sel = sim_cfg.get("dcd_selection")
    if yaml_dcd_sel and phase == "unbiased":
        md_top = _resolve_mdtraj_topology_for_selection(topology_path, topology)
        sub_idx = np.asarray(md_top.select(str(yaml_dcd_sel)), dtype=np.int64)
        if sub_idx.size == 0:
            raise ValueError(f"OpenMM.simulation.dcd_selection matched zero atoms: {yaml_dcd_sel!r}")
        sub_freq = int(sim_cfg.get("dcd_selection_freq") or dcd_freq or 50)
        fname_tpl = sim_cfg.get("dcd_selection_filename")
        if fname_tpl:
            sub_filename = str(fname_tpl).format(
                output_name=output_prefix,
                protocol=protocol_cfg["name"],
                phase=phase,
            )
        else:
            suffix = str(sim_cfg.get("dcd_selection_output_suffix", ".noh.dcd"))
            sub_filename = f"{output_prefix}{suffix}"
        sub_path = (work_dir / sub_filename).resolve()
        if sub_path in template_subset_paths:
            # The template's dcdSelection already writes this file; a second writer
            # on the same path would interleave frames. Accept only an identical spec.
            prev_freq, prev_idx = template_subset_paths[sub_path]
            if prev_freq != sub_freq or not np.array_equal(prev_idx, sub_idx):
                raise ValueError(
                    f"OpenMM.simulation.dcd_selection writes {sub_path.name}, which the "
                    "template's dcdSelection also writes with different atoms or frequency."
                )
        else:
            sub_top = _build_subset_openmm_topology(topology, sub_idx)
            sub_path.parent.mkdir(parents=True, exist_ok=True)
            sfh = sub_path.open("wb")
            swriter = app.DCDFile(sfh, sub_top, step_size_q, sub_freq, sub_freq, append=False)
            subset_writers.append((sub_freq, sub_idx, sfh, swriter))

    # Prepare Colvars writer
    cv_evaluator, colvars_freq = _resolve_colvars_evaluator(
        input_mode=input_mode,
        phase_conf=phase_conf,
        native_cfg=native_cfg,
        sim_cfg=sim_cfg,
        topology=topology,
        topology_path=topology_path,
        psf_path=psf_path,
        system=system,
        work_dir=work_dir,
        template_dir=template_dir,
        default_freq=dcd_freq if dcd_freq > 0 else 100,
    )
    cv_fh = None
    cv_path: Optional[Path] = None
    if cv_evaluator is not None:
        cv_path = work_dir / f"{output_prefix}.colvars.traj"
        cv_fh = cv_path.open("w", encoding="utf-8")
        cv_fh.write(format_colvars_header(cv_evaluator.column_names))
        cv_fh.flush()

    # Log phase banner
    report_interval = max(1, int(sim_cfg.get("report_interval", 5000)))
    log_handle.write(
        f"# phase={phase} output={output_prefix} steps={n_steps} dt_fs={timestep_fs} "
        f"T_K={temperature_K} barostat={barostat_type}({pressure_bar}) "
        f"platform={plat_name}({plat_props}) atoms={system.getNumParticles()}\n"
    )
    log_handle.write(
        f"# engine={cupo_status} | charmm_lj_folded={built['lj_folded']} "
        f"(sparse_nbfix_groups={built['nbfix_groups']})\n"
    )

    initial_rmsd_A: Optional[float] = None
    final_rmsd_A: Optional[float] = None
    if tmd_cv_force is not None:
        initial_rmsd_nm = float(tmd_cv_force.getCollectiveVariableValues(context)[0])
        initial_rmsd_A = initial_rmsd_nm * 10.0
        context.setParameter("target_rmsd", initial_rmsd_nm)
        log_handle.write(
            f"# TMD: atoms={len(tmd_atom_indices)} k={tmd_k_kcal:g} kcal/mol/A^2 "
            f"({tmd_k_mode}) initial_rmsd={initial_rmsd_A:.3f} A -> "
            f"target_rmsd={tmd_final_rmsd_nm * 10.0:.3f} A over {n_steps} steps\n"
        )
    log_handle.flush()

    # Chunked stepping loop: large step chunks keep the GPU busy between Python callbacks.
    current_step = 0
    is_periodic = box_vectors_nm is not None
    wall_start = time.perf_counter()

    try:
        while current_step < n_steps:
            # Compute step count to next scheduled event
            candidates = [n_steps - current_step]
            if dcd_freq > 0:
                candidates.append(dcd_freq - (current_step % dcd_freq))
            for sub_freq, _, _, _ in subset_writers:
                candidates.append(sub_freq - (current_step % sub_freq))
            if cv_fh is not None:
                candidates.append(colvars_freq - (current_step % colvars_freq))
            if tmd_cv_force is not None:
                candidates.append(tmd_update_interval - (current_step % tmd_update_interval))
            if report_interval > 0:
                candidates.append(report_interval - (current_step % report_interval))

            chunk = min(candidates)
            if tmd_cv_force is not None and initial_rmsd_A is not None:
                # Ramp target_rmsd linearly toward midpoint/end of chunk
                frac = min(1.0, (current_step + chunk) / float(n_steps))
                target_nm = (initial_rmsd_A * 0.1) * (1.0 - frac) + tmd_final_rmsd_nm * frac
                context.setParameter("target_rmsd", target_nm)

            integrator.step(chunk)
            current_step += chunk

            need_main_dcd = main_dcd_writer is not None and (current_step % dcd_freq == 0)
            need_subsets = [
                (sub_idx, swriter)
                for sub_freq, sub_idx, _, swriter in subset_writers
                if current_step % sub_freq == 0
            ]
            need_cv = cv_fh is not None and (current_step % colvars_freq == 0)
            need_log = (current_step % report_interval == 0) or (current_step == n_steps)

            if need_main_dcd or need_subsets or need_cv or need_log:
                state = context.getState(
                    getPositions=(need_main_dcd or bool(need_subsets) or need_cv),
                    getEnergy=need_log,
                    enforcePeriodicBox=False,
                )
                box_vecs = state.getPeriodicBoxVectors() if is_periodic else None
                pos_nm_arr: Optional[np.ndarray] = None
                if need_main_dcd or need_subsets or need_cv:
                    pos_q = state.getPositions(asNumpy=True)
                    pos_nm_arr = pos_q.value_in_unit(unit.nanometer)

                if need_main_dcd and main_dcd_writer is not None and pos_nm_arr is not None:
                    main_dcd_writer.writeModel(
                        pos_nm_arr * unit.nanometer, periodicBoxVectors=box_vecs
                    )

                if need_subsets and pos_nm_arr is not None:
                    for sub_idx, swriter in need_subsets:
                        swriter.writeModel(
                            pos_nm_arr[sub_idx] * unit.nanometer, periodicBoxVectors=box_vecs
                        )

                if need_cv and cv_fh is not None and cv_evaluator is not None and pos_nm_arr is not None:
                    box_A: Optional[np.ndarray] = None
                    if is_periodic and box_vecs is not None:
                        bmat = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
                        if np.allclose(bmat - np.diag(np.diag(bmat)), 0.0, atol=1e-4):
                            box_A = np.diag(bmat).astype(np.float64)
                    vals = cv_evaluator.evaluate_frame(pos_nm_arr * 10.0, box_A)
                    cv_fh.write(format_colvars_row(current_step, vals))

                if need_log:
                    elapsed = max(1e-9, time.perf_counter() - wall_start)
                    steps_per_s = current_step / elapsed
                    ns_per_day = steps_per_s * (timestep_fs * 1e-6) * 86400.0
                    epot = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                    extra_tmd = ""
                    if tmd_cv_force is not None:
                        cur_rmsd_A = float(tmd_cv_force.getCollectiveVariableValues(context)[0]) * 10.0
                        extra_tmd = f" rmsd={cur_rmsd_A:.3f}A"
                    log_handle.write(
                        f"step={current_step:8d}/{n_steps} epot={epot:12.2f} kJ/mol "
                        f"speed={ns_per_day:7.1f} ns/day{extra_tmd}\n"
                    )
                    log_handle.flush()

        # Save final restart state (OpenMM State XML + NAMD-compatible .coor/.vel/.xsc)
        final_state = context.getState(
            getPositions=True,
            getVelocities=True,
            getEnergy=True,
            enforcePeriodicBox=False,
        )
        if tmd_cv_force is not None:
            final_rmsd_A = float(tmd_cv_force.getCollectiveVariableValues(context)[0]) * 10.0

        state_xml_path = work_dir / f"{output_prefix}.state.xml"
        state_xml_path.write_text(mm.XmlSerializer.serialize(final_state), encoding="utf-8")

        final_pos_A = final_state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        final_vel_namd = (
            final_state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
            / NAMD_VEL_TO_NM_PER_PS
        )
        write_namd_bin(work_dir / f"{output_prefix}.coor", final_pos_A)
        write_namd_bin(work_dir / f"{output_prefix}.vel", final_vel_namd)
        if is_periodic:
            final_box_A = final_state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
            write_xsc(work_dir / f"{output_prefix}.xsc", final_box_A, step=current_step)

        wall_seconds = max(1e-9, time.perf_counter() - wall_start)
        ns_per_day = (current_step / wall_seconds) * (timestep_fs * 1e-6) * 86400.0
        log_handle.write(
            f"# completed phase={phase} steps={current_step} wall_s={wall_seconds:.2f} "
            f"ns_per_day={ns_per_day:.2f}\n"
        )
        log_handle.flush()
    finally:
        if main_dcd_fh is not None:
            main_dcd_fh.close()
        for _, _, sfh, _ in subset_writers:
            sfh.close()
        if cv_fh is not None:
            cv_fh.close()

    return {
        "phase": phase,
        "output_prefix": output_prefix,
        "steps": current_step,
        "timestep_fs": timestep_fs,
        "wall_seconds": round(wall_seconds, 3),
        "ns_per_day": round(ns_per_day, 2),
        "cupotential_active": cupo_active,
        "cupotential_status": cupo_status,
        "charmm_lj_folded": built["lj_folded"],
        "sparse_nbfix_groups": built["nbfix_groups"],
        "initial_rmsd_A": None if initial_rmsd_A is None else round(initial_rmsd_A, 4),
        "final_rmsd_A": None if final_rmsd_A is None else round(final_rmsd_A, 4),
        "colvars_file": None if cv_path is None else str(cv_path),
    }


def execute_job_spec(spec_path: Path) -> Dict[str, Any]:
    """Worker entry point that executes one isolated OpenMM job (TMD -> Unbiased)."""
    job_spec = json.loads(spec_path.read_text(encoding="utf-8"))
    work_dir = Path(job_spec["work_dir"]).resolve()
    result: Dict[str, Any] = {
        "job": job_spec["job"],
        "protocol": job_spec["protocol"]["name"],
        "target": job_spec.get("target"),
        "work_dir": str(work_dir),
        "mode": job_spec["device_mode"],
        "device": job_spec.get("device"),
        "phases": {},
    }

    phases_to_run: List[str] = []
    if job_spec.get("run_tmd", True):
        phases_to_run.append("tmd")
    if job_spec.get("run_unbiased", True):
        phases_to_run.append("unbiased")

    for phase in phases_to_run:
        log_path = work_dir / f"{phase}.log"
        with log_path.open("w", encoding="utf-8") as log_handle:
            log_handle.write(f"# job={job_spec['job']} phase={phase} work_dir={work_dir}\n")
            if job_spec.get("dry_run", False):
                log_handle.write("# dry run: OpenMM simulation was not executed\n")
                result["phases"][phase] = {"phase": phase, "status": "dry_run"}
                continue
            try:
                phase_stats = _run_single_phase(
                    phase=phase, job_spec=job_spec, log_handle=log_handle
                )
                phase_stats["status"] = "completed"
                result["phases"][phase] = phase_stats
            except Exception as exc:
                import traceback

                traceback.print_exc(file=log_handle)
                result.update(
                    status="failed",
                    failed_phase=phase,
                    error=f"{type(exc).__name__}: {exc}",
                )
                (work_dir / "job_result.json").write_text(
                    json.dumps(result, indent=2) + "\n", encoding="utf-8"
                )
                raise

    result["status"] = "dry_run" if job_spec.get("dry_run", False) else "completed"
    (work_dir / "job_result.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


# =========================================================
# === Job Preparation & Multi-GPU Orchestration ===
# =========================================================


def _load_protocols(
    config: Mapping[str, Any],
    input_mode: str,
    template_dir: Optional[Path],
    run_tmd: bool,
    run_unbiased: bool,
) -> List[OpenMMProtocol]:
    raw_protocols = config.get("protocols")
    if not isinstance(raw_protocols, list) or not raw_protocols:
        raise ValueError("OpenMM.protocols must contain at least one protocol.")

    protocols: List[OpenMMProtocol] = []
    names = set()
    for raw in raw_protocols:
        if not isinstance(raw, Mapping):
            raise TypeError("Each OpenMM protocol must be a mapping.")
        name = str(raw["name"])
        if name in names:
            raise ValueError(f"Duplicate OpenMM protocol name: {name!r}")
        names.add(name)

        proto = OpenMMProtocol(
            name=name,
            tmd_template=raw.get("tmd_template"),
            unbiased_template=raw.get("unbiased_template"),
            coordinates=raw.get("coordinates"),
            state_xml=raw.get("state_xml"),
            velocities=raw.get("velocities"),
            box_xsc=raw.get("box_xsc"),
            tmd_output_prefix=raw.get("tmd_output_prefix"),
            unbiased_output_prefix=raw.get("unbiased_output_prefix"),
        )

        if input_mode == "namd_templates":
            if template_dir is None:
                raise ValueError(
                    "OpenMM.template_path is required when OpenMM.input_mode is 'namd_templates'."
                )
            required_templates: List[Tuple[str, Optional[str]]] = []
            if run_tmd:
                required_templates.append(("tmd_template", proto.tmd_template))
            if run_unbiased:
                required_templates.append(("unbiased_template", proto.unbiased_template))
            for field_name, rel_name in required_templates:
                if not rel_name:
                    raise ValueError(
                        f"OpenMM protocol {name!r} requires {field_name} in namd_templates mode."
                    )
                source = (template_dir / rel_name).resolve()
                if not _is_within(source, template_dir):
                    raise ValueError(f"OpenMM template escapes template_path: {rel_name}")
                if not source.is_file():
                    raise FileNotFoundError(f"OpenMM template file does not exist: {source}")
        protocols.append(proto)
    return protocols


def _discover_targets(config: Mapping[str, Any]) -> Tuple[Path, List[Path], str]:
    target_config = config.get("targets", {})
    target_dir = _configured_path(target_config["path"])
    if not target_dir.is_dir():
        raise NotADirectoryError(f"OpenMM target path is not a directory: {target_dir}")

    pattern = str(target_config.get("pattern", "*.pdb"))
    recursive = bool(target_config.get("recursive", False))
    candidates = target_dir.rglob(pattern) if recursive else target_dir.glob(pattern)
    targets = sorted(path.resolve() for path in candidates if path.is_file())
    if not targets:
        raise FileNotFoundError(f"No OpenMM targets matched {pattern!r} under {target_dir}.")

    target_filename = str(target_config.get("target_filename", "output.pdb"))
    if Path(target_filename).name != target_filename or not target_filename:
        raise ValueError("OpenMM.targets.target_filename must be a plain filename.")
    if any(ch.isspace() for ch in target_filename):
        raise ValueError("OpenMM.targets.target_filename cannot contain whitespace.")
    return target_dir, targets, target_filename


def _stage_template_dir(template_dir: Path, work_dir: Path, copy_mode: str) -> None:
    """Stage template inputs into ``work_dir`` without duplicating large ``TOP_files`` trees."""
    work_dir.mkdir(parents=True, exist_ok=True)
    if copy_mode == "copy":
        shutil.copytree(template_dir, work_dir, dirs_exist_ok=True)
        return

    # Default "symlink_subdirs": copy top-level template files (small .conf/.in) and
    # symlink subdirectories (such as large TOP_files/toppar trees) when supported.
    for entry in sorted(template_dir.iterdir()):
        dst = work_dir / entry.name
        if entry.is_dir():
            try:
                os.symlink(entry.resolve(), dst, target_is_directory=True)
            except OSError:
                shutil.copytree(entry, dst)
        else:
            shutil.copy2(entry, dst)


def _materialize_for_write(path: Path, work_dir: Path) -> None:
    """Make ``path`` a real file of ``work_dir`` before it is rewritten.

    With ``template_copy_mode: symlink_subdirs`` a template in a subfolder is
    reached through a symlink to the shared template directory, so writing it
    would change the template for every other job. Symlinked folders on the
    way are replaced by real folders of per-entry symlinks, and the file itself
    by a copy; large sibling trees stay linked.
    """
    current = work_dir
    for part in path.relative_to(work_dir).parts[:-1]:
        current = current / part
        if current.is_symlink():
            source = current.resolve()
            current.unlink()
            current.mkdir()
            for entry in source.iterdir():
                os.symlink(entry, current / entry.name, target_is_directory=entry.is_dir())
    if path.is_symlink():
        source = path.resolve()
        path.unlink()
        shutil.copy2(source, path)


def _render_namd_placeholders_if_present(
    path: Path,
    replacements: Mapping[str, str],
    work_dir: Path,
) -> None:
    if not path.is_file():
        return
    text = path.read_text(encoding="utf-8", errors="ignore")
    updated = text
    for key, val in replacements.items():
        updated = updated.replace("{{" + key + "}}", val)
    unresolved = sorted(set(re.findall(r"\{\{([A-Z][A-Z0-9_]*)\}\}", updated)))
    if unresolved:
        raise ValueError(f"Unresolved placeholders in {path}: {', '.join(unresolved)}")
    if updated != text:
        _materialize_for_write(path, work_dir)
        path.write_text(updated, encoding="utf-8")


def _prepare_jobs(
    *,
    config: Mapping[str, Any],
    input_mode: str,
    template_dir: Optional[Path],
    output_dir: Path,
    target_dir: Optional[Path],
    targets: Optional[Sequence[Path]],
    target_filename: str,
    protocols: Sequence[OpenMMProtocol],
    force_constant: float,
    existing_policy: str,
    run_tmd: bool,
    run_unbiased: bool,
    device_mode: str,
    threads_per_job: int,
    dry_run: bool,
) -> Tuple[List[OpenMMJob], List[Dict[str, Any]]]:
    specifications: List[Tuple[str, Optional[Path], OpenMMProtocol, Path]] = []
    names = set()
    if targets:
        if target_dir is None:
            raise ValueError("target_dir is required when targets are provided.")
        for target in targets:
            rel_stem = target.relative_to(target_dir).with_suffix("").as_posix()
            for protocol in protocols:
                name = _safe_name(f"{rel_stem}__{protocol.name}")
                if name in names:
                    raise ValueError(f"OpenMM job-name collision: {name}")
                names.add(name)
                specifications.append((name, target, protocol, output_dir / name))
    else:
        if run_tmd:
            raise ValueError("TMD jobs require at least one target structure.")
        for protocol in protocols:
            name = _safe_name(protocol.name)
            if name in names:
                raise ValueError(f"OpenMM job-name collision: {name}")
            names.add(name)
            specifications.append((name, None, protocol, output_dir / name))

    if existing_policy not in ("error", "skip"):
        raise ValueError("OpenMM.existing_job_policy must be 'error' or 'skip'.")
    existing = [work_dir for _, _, _, work_dir in specifications if work_dir.exists()]
    if existing and existing_policy == "error":
        preview = ", ".join(str(p) for p in existing[:3])
        raise FileExistsError(
            f"OpenMM job directories already exist ({preview}). "
            "Choose a new output_dir or set existing_job_policy: skip."
        )

    copy_mode = str(config.get("template_copy_mode", "symlink_subdirs")).lower()

    def native_path(value: Any) -> Any:
        """Without template_path, native inputs are relative to the launch directory."""
        if template_dir is not None or not isinstance(value, str) or not value:
            return value
        return str(_configured_path(value))

    native = dict(config.get("native", {}))
    if input_mode == "native" and template_dir is None:
        for key in ("topology", "system_xml", "colvars_file"):
            native[key] = native_path(native.get(key))
        native["charmm_parameters"] = [
            native_path(entry) for entry in native.get("charmm_parameters") or []
        ]
        # Bare names such as amber14-all.xml are OpenMM's bundled force fields.
        native["forcefield_files"] = [
            native_path(entry) if isinstance(entry, str) and Path(entry).expanduser().exists() else entry
            for entry in native.get("forcefield_files") or []
        ] or native.get("forcefield_files")

    jobs: List[OpenMMJob] = []
    skipped: List[Dict[str, Any]] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for job_index, (name, target, protocol, work_dir) in enumerate(specifications):
        if work_dir.exists():
            skipped.append(
                {"job": name, "status": "skipped_existing", "work_dir": str(work_dir)}
            )
            continue

        if template_dir is not None:
            _stage_template_dir(template_dir, work_dir, copy_mode)
        else:
            work_dir.mkdir(parents=True, exist_ok=True)

        if target is not None:
            shutil.copy2(target, work_dir / target_filename)

        if input_mode == "namd_templates":
            replacements = {
                "TMD_FORCE_CONSTANT": f"{force_constant:g}",
                "TARGET_PDB": target_filename,
                "TARGET_SOURCE": "" if target is None else str(target),
                "JOB_NAME": name,
                "JOB_DIR": str(work_dir),
                "PROTOCOL": protocol.name,
            }
            if run_tmd and protocol.tmd_template:
                _render_namd_placeholders_if_present(
                    work_dir / protocol.tmd_template, replacements, work_dir
                )
            if run_unbiased and protocol.unbiased_template:
                _render_namd_placeholders_if_present(
                    work_dir / protocol.unbiased_template, replacements, work_dir
                )

        spec = {
            "job": name,
            "job_index": job_index,
            "input_mode": input_mode,
            "work_dir": str(work_dir),
            "template_dir": None if template_dir is None else str(template_dir),
            "target": None if target is None else str(target),
            "target_filename": target_filename,
            "tmd_force_constant": force_constant,
            "tmd_force_constant_mode": str(config.get("tmd_force_constant_mode", "per_atom")),
            "tmd_update_interval": int(config.get("tmd_update_interval", 50)),
            "run_tmd": run_tmd,
            "run_unbiased": run_unbiased,
            "dry_run": dry_run,
            "device_mode": device_mode,
            "device": None,  # Filled right before launch
            "threads": threads_per_job,
            "protocol": {
                "name": protocol.name,
                "tmd_template": protocol.tmd_template,
                "unbiased_template": protocol.unbiased_template,
                "coordinates": native_path(protocol.coordinates),
                "state_xml": native_path(protocol.state_xml),
                "velocities": native_path(protocol.velocities),
                "box_xsc": native_path(protocol.box_xsc),
                "tmd_output_prefix": protocol.tmd_output_prefix,
                "unbiased_output_prefix": protocol.unbiased_output_prefix,
            },
            "cupotential": dict(config.get("cupotential", {})),
            "platform": dict(config.get("platform", {})),
            "simulation": dict(config.get("simulation", {})),
            "native": native,
        }
        spec_path = work_dir / "openmm_job_spec.json"
        spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        jobs.append(OpenMMJob(name, target, protocol, work_dir, spec_path))

    return jobs, skipped


def _launch_job_subprocess(job: OpenMMJob, device: Optional[str], dry_run: bool) -> Dict[str, Any]:
    """Run one OpenMM job in a dedicated child Python process for clean GPU/VRAM isolation."""
    spec = json.loads(job.spec_path.read_text(encoding="utf-8"))
    spec["device"] = device
    job.spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

    if dry_run:
        return execute_job_spec(job.spec_path)

    module_root = str(Path(__file__).resolve().parents[1])
    child_env = os.environ.copy()
    existing_pythonpath = child_env.get("PYTHONPATH")
    child_env["PYTHONPATH"] = (
        module_root
        if not existing_pythonpath
        else os.pathsep.join((module_root, existing_pythonpath))
    )
    command = [
        sys.executable,
        "-m",
        "tools.openmm_md",
        "--run-job",
        str(job.spec_path),
    ]
    print(f"[{job.name}] openmm (device={device or 'cpu'}): launching isolated worker")
    completed = subprocess.run(command, cwd=job.work_dir, env=child_env, check=False)

    result_path = job.work_dir / "job_result.json"
    if result_path.is_file():
        result = json.loads(result_path.read_text(encoding="utf-8"))
    else:
        result = {
            "job": job.name,
            "protocol": job.protocol.name,
            "target": None if job.target is None else str(job.target),
            "work_dir": str(job.work_dir),
            "device": device,
        }

    if completed.returncode != 0:
        result.setdefault("status", "failed")
        result["return_code"] = completed.returncode
        return result
    result.setdefault("status", "completed")
    return result


def run_openmm_workflow(config: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Prepare and run all configured TMD -> unbiased OpenMM (+ cuPotential) jobs."""
    input_mode = str(config.get("input_mode", "namd_templates")).strip().lower()
    if input_mode not in ("namd_templates", "native"):
        raise ValueError(
            f"OpenMM.input_mode must be 'namd_templates' or 'native', got {input_mode!r}."
        )

    template_dir: Optional[Path] = None
    if config.get("template_path"):
        template_dir = _configured_path(config["template_path"])
        if not template_dir.is_dir():
            raise NotADirectoryError(f"OpenMM template_path is not a directory: {template_dir}")
    elif input_mode == "namd_templates":
        raise ValueError("OpenMM.template_path is required when OpenMM.input_mode is 'namd_templates'.")

    output_dir = _configured_path(config.get("output_dir", "./output_openmm"))
    if template_dir is not None and _is_within(output_dir, template_dir):
        raise ValueError("OpenMM.output_dir cannot be inside OpenMM.template_path.")

    force_constant = float(config.get("tmd_force_constant", 10000.0))
    if not math.isfinite(force_constant) or force_constant <= 0:
        raise ValueError("OpenMM.tmd_force_constant must be finite and positive.")

    execution = config.get("execution", {})
    device_mode = str(execution.get("device", "gpu")).lower()
    if device_mode not in ("cpu", "gpu"):
        raise ValueError("OpenMM.execution.device must be 'cpu' or 'gpu'.")
    parallel_jobs = _positive_int(
        execution.get("parallel_jobs", 1), "OpenMM.execution.parallel_jobs"
    )

    devices: List[Optional[str]] = [None]
    if device_mode == "gpu":
        raw_devices = execution.get("gpu", {}).get("devices", [])
        if not isinstance(raw_devices, list) or not raw_devices:
            raise ValueError("OpenMM.execution.gpu.devices must be a non-empty list.")
        devices = [str(d) for d in raw_devices]
        if parallel_jobs > len(devices):
            raise ValueError(
                "OpenMM.execution.parallel_jobs cannot exceed the number of GPU device slots."
            )
        threads_per_job = _positive_int(
            execution.get("gpu", {}).get("threads_per_job", 1),
            "OpenMM.execution.gpu.threads_per_job",
        )
    else:
        threads_per_job = _positive_int(
            execution.get("cpu", {}).get("threads_per_job", 4),
            "OpenMM.execution.cpu.threads_per_job",
        )

    phase_config = config.get("phases", {})
    run_tmd = bool(phase_config.get("tmd", True))
    run_unbiased = bool(phase_config.get("unbiased", True))
    if not run_tmd and not run_unbiased:
        raise ValueError("At least one OpenMM phase must be enabled.")

    protocols = _load_protocols(config, input_mode, template_dir, run_tmd, run_unbiased)
    if run_tmd or ("targets" in config and config["targets"].get("path")):
        target_dir, targets, target_filename = _discover_targets(config)
    else:
        target_dir, targets, target_filename = None, None, "output.pdb"

    dry_run = bool(execution.get("dry_run", False))

    jobs, results = _prepare_jobs(
        config=config,
        input_mode=input_mode,
        template_dir=template_dir,
        output_dir=output_dir,
        target_dir=target_dir,
        targets=targets,
        target_filename=target_filename,
        protocols=protocols,
        force_constant=force_constant,
        existing_policy=str(config.get("existing_job_policy", "error")).lower(),
        run_tmd=run_tmd,
        run_unbiased=run_unbiased,
        device_mode=device_mode,
        threads_per_job=threads_per_job,
        dry_run=dry_run,
    )

    # Lock per GPU slot index (allows duplicate device entries if the user deliberately
    # wants 2 jobs per GPU, while serializing jobs sharing the same slot).
    slot_locks = [threading.Lock() for _ in range(len(devices))]

    def execute(index: int, job: OpenMMJob) -> Dict[str, Any]:
        slot = index % len(devices)
        device = devices[slot] if device_mode == "gpu" else None
        if device is None:
            return _launch_job_subprocess(job, None, dry_run)
        with slot_locks[slot]:
            return _launch_job_subprocess(job, device, dry_run)

    with ThreadPoolExecutor(max_workers=parallel_jobs) as pool:
        future_jobs = {
            pool.submit(execute, index, job): job for index, job in enumerate(jobs)
        }
        for future in as_completed(future_jobs):
            results.append(future.result())

    results.sort(key=lambda item: item["job"])
    summary_path = output_dir / "openmm_summary.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    failed = [r for r in results if r.get("status") == "failed"]
    completed = [r for r in results if r.get("status") in ("completed", "dry_run")]
    print(
        f"OpenMM workflow finished: {len(completed)} completed, "
        f"{len(failed)} failed, {len(results) - len(completed) - len(failed)} skipped."
    )
    print(f"Summary: {summary_path}")
    if failed:
        names = ", ".join(r["job"] for r in failed)
        raise RuntimeError(f"OpenMM jobs failed: {names}")
    return results


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run parallel TMD and unbiased OpenMM (+ cuPotential) jobs"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", help="Path to Gen-COMPAS YAML config")
    group.add_argument(
        "--run-job",
        help="Internal worker mode: execute one prepared openmm_job_spec.json",
    )
    args = parser.parse_args(argv)

    if args.run_job:
        execute_job_spec(Path(args.run_job))
        return

    from common.config import load_config

    config = load_config(args.config)
    run_openmm_workflow(config["OpenMM"])


if __name__ == "__main__":
    main()
