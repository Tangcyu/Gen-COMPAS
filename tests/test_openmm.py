"""Tests for the OpenMM (+ NVIDIA cuPotential) MD engine, NAMD parser, and CV evaluator."""

from __future__ import annotations

import copy
from pathlib import Path

import mdtraj as md
import numpy as np
import pytest

from tools.colvars_eval import (
    ColvarsEvaluator,
    evaluate_trajectory_colvars,
    parse_colvars_file,
    parse_yaml_cvs,
    topology_atoms_from_mdtraj,
)
from tools.namd_parser import (
    parse_namd_config,
    read_namd_bin,
    read_xsc,
    resolve_namd_asset_path,
    write_namd_bin,
    write_xsc,
)
from tools.openmm_md import (
    fold_charmm_lj_into_nonbonded,
    load_charmm_parameters,
    run_openmm_workflow,
)
from tools.riteweight import (
    find_pairs_dcd_colvars,
    maybe_align_colvars,
    read_colvars_traj,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = PROJECT_ROOT / "examples"


def _has_openmm() -> bool:
    try:
        import openmm  # noqa: F401
        return True
    except ImportError:
        return False


def _has_openmm_cuda() -> bool:
    if not _has_openmm():
        return False
    import openmm as mm
    import openmm.unit as unit

    try:
        plat = mm.Platform.getPlatformByName("CUDA")
        sys_test = mm.System()
        sys_test.addParticle(1.0)
        integ = mm.VerletIntegrator(1.0 * unit.femtosecond)
        ctx = mm.Context(sys_test, integ, plat)
        del ctx, integ
        return True
    except Exception:
        return False


def _has_cupotential() -> bool:
    if not _has_openmm_cuda():
        return False
    try:
        import nv_openmm_plugin as nv

        _ = nv.NonbondedForce
        return True
    except Exception:
        return False


# =========================================================
# === NAMD Parser & Binary I/O Tests ===
# =========================================================


def test_namd_binary_coor_vel_and_xsc_roundtrip(tmp_path: Path):
    coords = np.array([[1.25, -2.5, 3.75], [4.0, 5.125, -6.5]], dtype=np.float64)
    coor_path = tmp_path / "test.coor"
    write_namd_bin(coor_path, coords)
    loaded = read_namd_bin(coor_path)
    np.testing.assert_allclose(loaded, coords, atol=1e-12)

    box = np.diag([42.5, 43.0, 44.25])
    origin = np.array([1.0, -2.0, 0.5])
    xsc_path = tmp_path / "test.xsc"
    write_xsc(xsc_path, box, step=5000, origin_A=origin)
    loaded_box, loaded_origin = read_xsc(xsc_path)
    np.testing.assert_allclose(loaded_box, box, atol=1e-8)
    np.testing.assert_allclose(loaded_origin, origin, atol=1e-8)


def test_parse_all_example_namd_configs():
    trp_tmd = parse_namd_config(EXAMPLES_DIR / "0.DEMO_Trp-cage/NAMD_inputs/TMD.A.conf")
    assert trp_tmd.structure.endswith("input.psf")
    assert trp_tmd.effective_temperature_K == pytest.approx(290.0)
    assert trp_tmd.cutoff_A == pytest.approx(12.0)
    assert trp_tmd.switchdist_A == pytest.approx(10.0)
    assert trp_tmd.pme is True
    assert trp_tmd.langevin_piston is True
    assert trp_tmd.tmd is True
    assert trp_tmd.tmd_k == pytest.approx(100.0)
    assert trp_tmd.tmd_last_step == 50000
    assert len(trp_tmd.parameters) == 50

    nanma = parse_namd_config(EXAMPLES_DIR / "1.NANMA/NAMD_inputs/TMD.A.conf")
    assert nanma.timestep_fs == pytest.approx(0.5)
    assert nanma.pme is False
    assert nanma.langevin_piston is False

    triala = parse_namd_config(EXAMPLES_DIR / "2.Trialanine/NAMD_inputs/TMD.A.conf")
    assert triala.amber is True
    assert triala.parmfile.endswith("trialanine.parm7")

    nachr = parse_namd_config(EXAMPLES_DIR / "6.nAChR/NAMD_inputs/Unbiased.A.conf")
    assert nachr.timestep_fs == pytest.approx(4.0)
    assert nachr.use_flexible_cell is True
    assert nachr.use_constant_ratio is True
    assert nachr.dcd_selection_enabled is True
    assert "soluteonly" in nachr.dcd_selections
    assert nachr.dcd_selections["soluteonly"].freq == 25
    assert nachr.dcd_selections["soluteonly"].output_file == "Unbiased.A.noh.dcd"


def test_resolve_namd_asset_falls_back_from_stale_absolute_path():
    rbp_dir = EXAMPLES_DIR / "3.RBP/NAMD_inputs"
    rbp_tmd = parse_namd_config(rbp_dir / "TMD.A.conf")
    # RBP's TMD.A.conf references an external developer path; resolver must find local copy.
    resolved = resolve_namd_asset_path(rbp_tmd.parameters[0], rbp_dir)
    assert resolved.is_file()
    assert resolved.name == "par_all36m_prot.prm"


# =========================================================
# === Pure-Python Colvars Parser & Evaluator Tests ===
# =========================================================


def test_parse_and_evaluate_trpcage_colvars(tmp_path: Path):
    base = EXAMPLES_DIR / "0.DEMO_Trp-cage/NAMD_inputs"
    psf = base / "TOP_files/input.psf"
    folded = base / "folded.pdb"
    top = md.load_psf(str(psf))
    atoms = topology_atoms_from_mdtraj(top, psf_path=psf)

    spec = parse_colvars_file(base / "colvars.in", atoms, work_dir=base)
    assert spec.traj_frequency == 50
    assert [cv.name for cv in spec.colvars] == ["RMSD_CA", "RMSD_hx", "end_to_end", "Rg"]

    # Evaluate on folded.pdb -> RMSDs to folded.pdb must be ~0!
    traj_folded = md.load(str(folded))
    # Build full-system frame placing folded coordinates in protein atoms
    traj_a = md.load(str(base / "TOP_files/Unbiased_A.pdb"), top=str(psf))
    evaluator = ColvarsEvaluator(spec, atoms)
    vals_a = evaluator.evaluate_frame(traj_a.xyz[0] * 10.0)
    assert len(vals_a) == 4
    assert all(np.isfinite(vals_a))
    assert vals_a[2] > 0.0 and vals_a[3] > 0.0

    # Verify folded protein has ~0 RMSD to itself
    folded_atoms = topology_atoms_from_mdtraj(traj_folded.topology)
    spec_folded = parse_colvars_file(base / "colvars.in", folded_atoms, work_dir=base)
    vals_folded = ColvarsEvaluator(spec_folded, folded_atoms).evaluate_frame(
        traj_folded.xyz[0] * 10.0
    )
    assert vals_folded[0] == pytest.approx(0.0, abs=1e-5)
    assert vals_folded[1] == pytest.approx(0.0, abs=1e-5)

    # Verify written .colvars.traj parses cleanly with tools.riteweight.read_colvars_traj
    out_traj = evaluate_trajectory_colvars(
        traj_a, spec, atoms, tmp_path / "unbias.A.colvars.traj", step_interval=50, first_step=50
    )
    df = read_colvars_traj(str(out_traj))
    assert list(df.columns) == ["step", "RMSD_CA", "RMSD_hx", "end_to_end", "Rg"]
    assert len(df) == 1
    assert df["RMSD_CA"].iloc[0] == pytest.approx(vals_a[0], rel=1e-6)


def test_nanma_dihedrals_match_mdtraj():
    base = EXAMPLES_DIR / "1.NANMA/NAMD_inputs"
    psf = base / "TOP_files/alad.psf"
    traj = md.load(str(base / "TOP_files/A.pdb"), top=str(psf))
    atoms = topology_atoms_from_mdtraj(traj.topology, psf_path=psf)
    spec = parse_colvars_file(base / "colvars.in", atoms, work_dir=base)
    assert [cv.name for cv in spec.colvars] == ["phi", "psi", "theta"]

    vals = ColvarsEvaluator(spec, atoms).evaluate_frame(traj.xyz[0] * 10.0)
    # Compare against MDTraj compute_dihedrals (0-based indices)
    quads = np.array([[4, 6, 8, 14], [6, 8, 14, 16], [5, 4, 6, 8]])
    ref_deg = np.degrees(md.compute_dihedrals(traj, quads)[0])
    np.testing.assert_allclose(vals, ref_deg, atol=1e-4)


def test_rbp_and_aac_complex_colvars_parse():
    # RBP uses psfSegID + atomNameResidueRange + atomNumbersRange + multi-component distance + angle
    rbp_base = EXAMPLES_DIR / "3.RBP/NAMD_inputs"
    rbp_psf = rbp_base / "TOP_files/solvate.psf"
    rbp_top = md.load_psf(str(rbp_psf))
    rbp_atoms = topology_atoms_from_mdtraj(rbp_top, psf_path=rbp_psf)
    rbp_spec = parse_colvars_file(
        rbp_base / "TOP_files/colvars.in", rbp_atoms, work_dir=rbp_base
    )
    assert [cv.name for cv in rbp_spec.colvars] == ["hinge", "distZ", "distpocket", "RMSD_pocket"]
    assert len(rbp_spec.colvars[2].components) == 3  # 3 summed distances in distpocket
    assert len(rbp_spec.colvars[0].components[0].groups[0]) == 124  # CA 1-100 + 236-259

    # AAC holo uses multi-component distances + multi-atom COM groups
    aac_base = EXAMPLES_DIR / "4.AAC/2.holo/NAMD_inputs"
    aac_psf = aac_base / "TOP_files/input.psf"
    aac_top = md.load_psf(str(aac_psf))
    aac_atoms = topology_atoms_from_mdtraj(aac_top, psf_path=aac_psf)
    aac_spec = parse_colvars_file(aac_base / "colvars.in", aac_atoms, work_dir=aac_base)
    names = [cv.name for cv in aac_spec.colvars]
    assert "coplanar_1" in names and "ADP_coplanar_1" in names
    coplanar_1 = next(cv for cv in aac_spec.colvars if cv.name == "coplanar_1")
    assert len(coplanar_1.components) == 3


def test_yaml_cv_specification():
    base = EXAMPLES_DIR / "1.NANMA/NAMD_inputs"
    psf = base / "TOP_files/alad.psf"
    traj = md.load(str(base / "TOP_files/A.pdb"), top=str(psf))
    atoms = topology_atoms_from_mdtraj(traj.topology, psf_path=psf)

    yaml_cvs = [
        {"name": "phi", "type": "dihedral", "group1": [4], "group2": [6], "group3": [8], "group4": [14]},
        {"name": "end_dist", "type": "distance", "group1": [4], "group2": [16]},
        {"name": "rg_heavy", "type": "gyration", "selection": "not element H"},
        {"name": "rmsd_a", "type": "rmsd", "selection": "not element H", "reference_pdb": str(base / "TOP_files/A.pdb")},
    ]
    spec = parse_yaml_cvs(yaml_cvs, atoms, mdtraj_topology=traj.topology, traj_frequency=10)
    vals = ColvarsEvaluator(spec, atoms).evaluate_frame(traj.xyz[0] * 10.0)
    assert vals[1] > 0.0
    assert vals[2] > 0.0
    assert vals[3] == pytest.approx(0.0, abs=1e-5)


# =========================================================
# === OpenMM Workflow Tests ===
# =========================================================


def test_openmm_unbiased_only_dry_run_does_not_require_targets(tmp_path: Path):
    templates = tmp_path / "templates"
    templates.mkdir()
    for state in ("A", "B"):
        (templates / f"TMD.{state}.conf").write_text("TMDk 1\nTMDFile output.pdb\n", encoding="utf-8")
        (templates / f"Initial.{state}.conf").write_text(f"# initial {state}\n", encoding="utf-8")

    config = {
        "input_mode": "namd_templates",
        "template_path": str(templates),
        "output_dir": str(tmp_path / "jobs"),
        "tmd_force_constant": 10.0,
        "protocols": [
            {"name": state, "tmd_template": f"TMD.{state}.conf", "unbiased_template": f"Initial.{state}.conf"}
            for state in ("A", "B")
        ],
        "phases": {"tmd": False, "unbiased": True},
        "execution": {"device": "cpu", "parallel_jobs": 2, "dry_run": True},
    }
    results = run_openmm_workflow(config)
    assert [r["job"] for r in results] == ["A", "B"]
    assert all(r["target"] is None for r in results)
    assert all(r["status"] == "dry_run" for r in results)
    assert (tmp_path / "jobs" / "openmm_summary.json").is_file()


@pytest.mark.skipif(not _has_openmm(), reason="OpenMM is not installed")
def test_openmm_nanma_vacuum_tmd_and_unbiased_riteweight_compat(tmp_path: Path):
    """End-to-end CHARMM vacuum TMD -> Unbiased run verifying stock fallback + RiteWeight pairing."""
    base = EXAMPLES_DIR / "1.NANMA/NAMD_inputs"
    target_dir = tmp_path / "targets"
    target_dir.mkdir()

    # Build a target PDB from state B with occupancy=1 on all heavy atoms
    b_lines = []
    for line in (base / "TOP_files/B.pdb").read_text(encoding="utf-8").splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            atom_name = line[12:16].strip()
            occ = 0.0 if atom_name.startswith("H") else 1.0
            line = f"{line[:54]}{occ:6.2f}{line[60:]}"
        b_lines.append(line)
    (target_dir / "target_0.pdb").write_text("\n".join(b_lines) + "\n", encoding="utf-8")

    out_dir = tmp_path / "openmm_jobs"
    config = {
        "input_mode": "namd_templates",
        "template_path": str(base),
        "output_dir": str(out_dir),
        "tmd_force_constant": 500.0,
        "tmd_force_constant_mode": "per_atom",
        "tmd_update_interval": 20,
        "cupotential": {"enabled": True, "fallback_to_stock": True, "fold_charmm_lj": True},
        "platform": {"name": "CPU"},
        "simulation": {
            "tmd_steps": 400,
            "tmd_dcd_freq": 100,
            "unbiased_steps": 300,
            "unbiased_dcd_freq": 30,
            "colvars_freq": 30,
            "random_seed": 42,
            "report_interval": 100,
        },
        "targets": {"path": str(target_dir), "pattern": "*.pdb", "target_filename": "output.pdb"},
        "protocols": [
            {"name": "A", "tmd_template": "TMD.A.conf", "unbiased_template": "Unbiased.A.conf"}
        ],
        "phases": {"tmd": True, "unbiased": True},
        "execution": {"device": "cpu", "parallel_jobs": 1, "dry_run": False, "cpu": {"threads_per_job": 2}},
    }

    results = run_openmm_workflow(config)
    assert len(results) == 1
    res = results[0]
    assert res["status"] == "completed"
    # Vacuum/CPU must cleanly fall back to stock OpenMM
    assert res["phases"]["tmd"]["cupotential_active"] is False
    assert res["phases"]["unbiased"]["cupotential_active"] is False
    assert res["phases"]["tmd"]["final_rmsd_A"] < res["phases"]["tmd"]["initial_rmsd_A"]

    # Verify RiteWeight can pair and align the generated DCD and .colvars.traj!
    pairs = find_pairs_dcd_colvars(
        [str(out_dir)],
        dcd_pattern="*Unbias.[AB].dcd",
        colvars_pattern="*Unbias.[AB].colvars.traj",
        tag_re=r"\.([AB])(?:\.|$)",
    )
    assert len(pairs) == 1
    dcd_path, col_path = pairs[0]
    traj = md.load(dcd_path, top=str(base / "TOP_files/alad.psf"))
    df = read_colvars_traj(col_path)
    aligned, action = maybe_align_colvars(df, traj.n_frames, allow_skip_first=True)
    assert action == "ok"
    assert traj.n_frames == 10
    assert list(aligned.columns) == ["step", "phi", "psi", "theta"]


@pytest.mark.skipif(not _has_openmm(), reason="OpenMM is not installed")
def test_openmm_native_amber_and_yaml_cvs(tmp_path: Path):
    """End-to-end native OpenMM mode using AMBER parm7 + declarative YAML CVs."""
    base = EXAMPLES_DIR / "2.Trialanine/NAMD_inputs"
    target_dir = tmp_path / "targets"
    target_dir.mkdir()
    b_lines = []
    for line in (base / "TOP_files/B.pdb").read_text(encoding="utf-8").splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            atom_name = line[12:16].strip()
            occ = 0.0 if atom_name.startswith("H") else 1.0
            line = f"{line[:54]}{occ:6.2f}{line[60:]}"
        b_lines.append(line)
    (target_dir / "target_0.pdb").write_text("\n".join(b_lines) + "\n", encoding="utf-8")

    out_dir = tmp_path / "openmm_native_amber"
    config = {
        "input_mode": "native",
        "template_path": str(base),
        "output_dir": str(out_dir),
        "tmd_force_constant": 200.0,
        "tmd_update_interval": 25,
        "cupotential": {"enabled": False},
        "platform": {"name": "CPU"},
        "simulation": {
            "timestep_fs": 0.5,
            "temperature_K": 300.0,
            "friction_per_ps": 1.0,
            "constraints": "None",
            "nonbonded_method": "NoCutoff",
            "tmd_steps": 200,
            "tmd_dcd_freq": 100,
            "unbiased_steps": 200,
            "unbiased_dcd_freq": 50,
            "colvars_freq": 50,
            "random_seed": 7,
        },
        "native": {
            "system_type": "amber",
            "topology": "TOP_files/trialanine.parm7",
            "cvs": [
                {"name": "phi1", "type": "dihedral", "group1": [4], "group2": [6], "group3": [8], "group4": [14]},
                {"name": "rg_heavy", "type": "gyration", "selection": "not element H"},
            ],
        },
        "targets": {"path": str(target_dir), "pattern": "*.pdb", "target_filename": "output.pdb"},
        "protocols": [
            {
                "name": "A",
                "coordinates": "TOP_files/A.pdb",
                "tmd_output_prefix": "TMD.A",
                "unbiased_output_prefix": "Unbiased.A",
            }
        ],
        "phases": {"tmd": True, "unbiased": True},
        "execution": {"device": "cpu", "parallel_jobs": 1, "dry_run": False, "cpu": {"threads_per_job": 2}},
    }
    results = run_openmm_workflow(config)
    assert results[0]["status"] == "completed"
    col_path = Path(results[0]["work_dir"]) / "Unbiased.A.colvars.traj"
    dcd_path = Path(results[0]["work_dir"]) / "Unbiased.A.dcd"
    assert col_path.is_file() and dcd_path.is_file()
    df = read_colvars_traj(str(col_path))
    assert list(df.columns) == ["step", "phi1", "rg_heavy"]
    assert len(df) == 4


@pytest.mark.skipif(not _has_cupotential(), reason="CUDA + nv_openmm_plugin (cuPotential) required")
def test_openmm_cupotential_trpcage_charmm_lj_fold_and_e2e_gpu(tmp_path: Path):
    """Verify CHARMM36m LJ folding accuracy + full GPU cuPotential TMD -> Unbiased on Trp-cage."""
    import openmm as mm
    import openmm.app as app
    import openmm.unit as unit

    base = EXAMPLES_DIR / "0.DEMO_Trp-cage/NAMD_inputs"
    top_dir = base / "TOP_files"
    psf = app.CharmmPsfFile(str(top_dir / "input.psf"))
    pdb_a = app.PDBFile(str(top_dir / "Unbiased_A.pdb"))
    vecs_A, _ = read_xsc(top_dir / "Unbiased_A.xsc")
    psf.setBox(
        float(vecs_A[0, 0]) * unit.angstrom,
        float(vecs_A[1, 1]) * unit.angstrom,
        float(vecs_A[2, 2]) * unit.angstrom,
    )
    tmd_conf = parse_namd_config(base / "TMD.A.conf")
    prms = [resolve_namd_asset_path(p, base) for p in tmd_conf.parameters]
    params = load_charmm_parameters(psf, prms)

    sys_raw = psf.createSystem(
        params,
        nonbondedMethod=app.PME,
        nonbondedCutoff=1.2 * unit.nanometer,
        switchDistance=1.0 * unit.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
    )
    sys_folded = copy.deepcopy(sys_raw)
    folded, n_nbfix = fold_charmm_lj_into_nonbonded(
        sys_folded, psf, params, cutoff_nm=1.2, switch_distance_nm=1.0
    )
    assert folded is True
    assert n_nbfix == 3

    # Verify exact potential-energy equivalence (< 0.1 kJ/mol out of -99,118 kJ/mol)
    plat = mm.Platform.getPlatformByName("CUDA")
    energies = []
    for sys_obj in (sys_raw, sys_folded):
        integ = mm.VerletIntegrator(1.0 * unit.femtosecond)
        ctx = mm.Context(sys_obj, integ, plat, {"DeviceIndex": "0", "Precision": "mixed"})
        ctx.setPeriodicBoxVectors(
            mm.Vec3(*vecs_A[0]) * unit.angstrom,
            mm.Vec3(*vecs_A[1]) * unit.angstrom,
            mm.Vec3(*vecs_A[2]) * unit.angstrom,
        )
        ctx.setPositions(pdb_a.positions)
        energies.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        del ctx, integ
    assert abs(energies[0] - energies[1]) < 0.1

    # Run end-to-end GPU cuPotential TMD -> Unbiased job via run_openmm_workflow!
    target_dir = tmp_path / "targets"
    target_dir.mkdir()
    # Use folded.pdb with occupancy=1 on CA atoms as a realistic target PDB (solute-prefix!)
    f_lines = []
    for line in (base / "folded.pdb").read_text(encoding="utf-8").splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            occ = 1.0 if line[12:16].strip() == "CA" else 0.0
            line = f"{line[:54]}{occ:6.2f}{line[60:]}"
        f_lines.append(line)
    (target_dir / "target_0.pdb").write_text("\n".join(f_lines) + "\n", encoding="utf-8")

    out_dir = tmp_path / "openmm_trpcage_gpu"
    config = {
        "input_mode": "namd_templates",
        "template_path": str(base),
        "output_dir": str(out_dir),
        "tmd_force_constant": 500.0,
        "tmd_force_constant_mode": "per_atom",
        "tmd_update_interval": 25,
        "cupotential": {
            "enabled": True,
            "fallback_to_stock": False,
            "fold_charmm_lj": True,
            "com_frequency": 100,
        },
        "platform": {"name": "CUDA", "precision": "mixed"},
        "simulation": {
            "tmd_steps": 500,
            "tmd_dcd_freq": 250,
            "unbiased_steps": 500,
            "unbiased_dcd_freq": 50,
            "colvars_freq": 50,
            "report_interval": 250,
            "random_seed": 123,
            "dcd_selection": "protein and not element H",
            "dcd_selection_freq": 50,
            "dcd_selection_filename": "Unbiased.noh.{protocol}.dcd",
        },
        "targets": {"path": str(target_dir), "pattern": "*.pdb", "target_filename": "output.pdb"},
        "protocols": [
            {"name": "A", "tmd_template": "TMD.A.conf", "unbiased_template": "Unbiased.A.conf"}
        ],
        "phases": {"tmd": True, "unbiased": True},
        "execution": {"device": "gpu", "parallel_jobs": 1, "dry_run": False, "gpu": {"devices": ["0"], "threads_per_job": 1}},
    }

    results = run_openmm_workflow(config)
    assert len(results) == 1
    res = results[0]
    assert res["status"] == "completed"
    assert res["phases"]["tmd"]["cupotential_active"] is True
    assert res["phases"]["unbiased"]["cupotential_active"] is True
    assert res["phases"]["tmd"]["charmm_lj_folded"] is True
    assert res["phases"]["tmd"]["final_rmsd_A"] < res["phases"]["tmd"]["initial_rmsd_A"]

    # Verify RiteWeight pairs Unbiased.noh.A.dcd + unbias.A.colvars.traj with trp_noh.psf!
    pairs = find_pairs_dcd_colvars(
        [str(out_dir)],
        dcd_pattern="Unbiased.noh.[AB].dcd",
        colvars_pattern="unbias.[AB].colvars.traj",
        tag_re=r"\.([AB])(?:\.|$)",
    )
    assert len(pairs) == 1
    dcd_path, col_path = pairs[0]
    noh_psf = EXAMPLES_DIR / "0.DEMO_Trp-cage/Dataset/trp_noh.psf"
    traj_noh = md.load(dcd_path, top=str(noh_psf))
    df = read_colvars_traj(col_path)
    aligned, action = maybe_align_colvars(df, traj_noh.n_frames, allow_skip_first=True)
    assert action == "ok"
    assert traj_noh.n_frames == 10
    assert list(aligned.columns) == ["step", "RMSD_CA", "RMSD_hx", "end_to_end", "Rg"]


# =========================================================
# === Regression tests (review fixes) ===
# =========================================================


def _nanma_frame():
    base = EXAMPLES_DIR / "1.NANMA/NAMD_inputs"
    psf = base / "TOP_files/alad.psf"
    traj = md.load(str(base / "TOP_files/A.pdb"), top=str(psf))
    return base, traj, topology_atoms_from_mdtraj(traj.topology, psf_path=psf)


def test_colvars_gyration_and_coordnum_follow_colvars_definitions(tmp_path: Path):
    base, traj, atoms = _nanma_frame()
    colvars = tmp_path / "colvars.in"
    colvars.write_text(
        "colvar {\n  name rg\n  gyration {\n    atoms { atomNumbers { 1 5 7 9 15 } }\n  }\n}\n"
        "colvar {\n  name cn\n  coordNum {\n    group1 { atomNumbers { 5 } }\n"
        "    group2 { atomNumbers { 17 } }\n  }\n}\n",
        encoding="utf-8",
    )
    spec = parse_colvars_file(colvars, atoms, work_dir=base)
    assert spec.colvars[1].components[0].cutoff_A == 4.0  # Colvars default cutoff
    rg, _ = ColvarsEvaluator(spec, atoms).evaluate_frame(traj.xyz[0] * 10.0)
    # Colvars gyration: unweighted, about the centre of geometry.
    xyz = traj.xyz[0][[0, 4, 6, 8, 14]] * 10.0
    expected = np.sqrt(np.mean(np.sum((xyz - xyz.mean(axis=0)) ** 2, axis=1)))
    assert rg == pytest.approx(expected, rel=1e-6)


def test_colvars_unsupported_components_fail_and_biases_warn(tmp_path: Path):
    base, _, atoms = _nanma_frame()
    colvars = tmp_path / "colvars.in"
    colvars.write_text(
        "colvar {\n  name xy\n  distanceXY {\n    main { atomNumbers { 5 } }\n"
        "    ref { atomNumbers { 17 } }\n  }\n}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="distanceXY"):
        parse_colvars_file(colvars, atoms, work_dir=base)

    colvars.write_text(
        "colvar {\n  name d\n  distance {\n    group1 { atomNumbers { 5 } }\n"
        "    group2 { atomNumbers { 17 } }\n  }\n}\n"
        "harmonic {\n  colvars d\n  centers 5.0\n  forceConstant 1.0\n}\n",
        encoding="utf-8",
    )
    with pytest.warns(UserWarning, match="ignored by the OpenMM engine"):
        spec = parse_colvars_file(colvars, atoms, work_dir=base)
    assert [cv.name for cv in spec.colvars] == ["d"]


def test_rendering_a_template_in_a_symlinked_subfolder_keeps_the_shared_template(tmp_path: Path):
    templates = tmp_path / "templates"
    (templates / "confs").mkdir(parents=True)
    shared = templates / "confs" / "TMD.A.conf"
    shared.write_text("# job {{JOB_NAME}}\nTMDk 1\nTMDFile output.pdb\n", encoding="utf-8")
    (templates / "confs" / "other.prm").write_text("* parameters\n", encoding="utf-8")
    targets = tmp_path / "targets"
    targets.mkdir()
    for index in range(2):
        (targets / f"t{index}.pdb").write_text("END\n", encoding="utf-8")

    config = {
        "input_mode": "namd_templates",
        "template_path": str(templates),
        "output_dir": str(tmp_path / "jobs"),
        "tmd_force_constant": 10.0,
        "targets": {"path": str(targets), "pattern": "*.pdb", "target_filename": "output.pdb"},
        "protocols": [{"name": "A", "tmd_template": "confs/TMD.A.conf", "unbiased_template": None}],
        "phases": {"tmd": True, "unbiased": False},
        "execution": {"device": "cpu", "parallel_jobs": 1, "dry_run": True},
    }
    results = run_openmm_workflow(config)
    assert shared.read_text(encoding="utf-8").startswith("# job {{JOB_NAME}}\n")
    for result in results:
        rendered = Path(result["work_dir"]) / "confs" / "TMD.A.conf"
        assert not rendered.is_symlink() and not rendered.parent.is_symlink()
        assert rendered.read_text(encoding="utf-8").startswith(f"# job {result['job']}\n")
        assert (rendered.parent / "other.prm").is_symlink()


@pytest.mark.skipif(not _has_openmm(), reason="OpenMM is not installed")
def test_minimization_before_tmd_does_not_pull_onto_the_target(tmp_path: Path):
    base = EXAMPLES_DIR / "1.NANMA/NAMD_inputs"
    target_dir = tmp_path / "targets"
    target_dir.mkdir()
    lines = []
    for line in (base / "TOP_files/B.pdb").read_text(encoding="utf-8").splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            occ = 0.0 if line[12:16].strip().startswith("H") else 1.0
            line = f"{line[:54]}{occ:6.2f}{line[60:]}"
        lines.append(line)
    (target_dir / "target_0.pdb").write_text("\n".join(lines) + "\n", encoding="utf-8")

    config = {
        "input_mode": "namd_templates",
        "template_path": str(base),
        "output_dir": str(tmp_path / "jobs"),
        "tmd_force_constant": 10000.0,
        "cupotential": {"enabled": False},
        "platform": {"name": "CPU"},
        "simulation": {"tmd_steps": 20, "tmd_dcd_freq": 10, "minimize_before_tmd": True,
                       "random_seed": 1, "report_interval": 10},
        "targets": {"path": str(target_dir), "pattern": "*.pdb", "target_filename": "output.pdb"},
        "protocols": [{"name": "A", "tmd_template": "TMD.A.conf", "unbiased_template": "Unbiased.A.conf"}],
        "phases": {"tmd": True, "unbiased": False},
        "execution": {"device": "cpu", "parallel_jobs": 1, "dry_run": False, "cpu": {"threads_per_job": 1}},
    }
    result = run_openmm_workflow(config)[0]
    assert result["status"] == "completed"
    # A minimizer pulled by target_rmsd = 0 ended near 0.02 A; A -> B starts near 1.3 A.
    assert result["phases"]["tmd"]["initial_rmsd_A"] > 0.5
