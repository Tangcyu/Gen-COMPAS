# Unreleased changes on `dev` (since v0.2.0)

Two defaults change results: diffusion now uses the enhanced model, and RiteWeight
and VCN use sequential internal coordinates. NAMD remains the default MD engine;
OpenMM is opt-in. Read the upgrade notes before continuing a run started with v0.2.0.

## Highlights

### 1. Enhanced diffusion model (new default)

- **Selection:** without a `Generative.variant` key the workflow uses the enhanced model
  (`utils/model_v2.py`, `utils/diffusion_v2.py`, `common/diffusion_v2_train.py`,
  `common/diffusion_v2_sample.py`), configured under `Generative.enhanced`. The published
  model (`utils/model.py`, `utils/diffusion.py`, `common/diffusion_sample.py`, unchanged)
  runs with `Generative.variant: original`. Every training and sampling log states which
  model ran.
- **Architecture:** vector-geometric hierarchical atom GNN with Gaussian RBF distance
  features, explicit 1-2/1-3 covalent edge types, batched k-NN (row-chunked for
  `N > 2048`), AdaLN-Zero time conditioning, and interleaved pair-biased residue
  transformer blocks.
- **Diffusion and losses:** isotropic 3D scalar normalization, zero-terminal-SNR cosine
  schedule, zero-CoM `v`-prediction with floored Min-SNR-gamma weighting, and SNR-gated
  bond-length, 1-3 angle, local pairwise distance, and steric-clash hinge losses.
- **Training and sampling:** EMA weights, held-out validation checkpointing, BF16
  autocast, DDIM/DDPM/Heun samplers (default 50 steps) with variance-preserving
  collective exploration (`noise_schedule_mode: annealed`), a deterministic refinement
  tail with Tweedie `x0` readout, optional local stereochemistry refinement
  (`geometry_refinement`), Kabsch alignment, and `generation_diagnostics.json`.
- **Noise scale:** `noise_scale` has a different scale for this model. Values up to 1
  give ordinary stochastic sampling; values above 1 add residue-correlated collective
  exploration. Useful values are roughly 0.5-3 (default 1.5). The AutoNoise default
  bounds `[0.5, 5.0]` suit it.
- **Chirality guidance (optional, off by default):** `chirality_guidance` rotates side
  chains with an inverted CA centre onto the L configuration in the predicted `x0` during
  late sampling steps; `chirality_guidance_final` also applies it to the final readout.
  It requires a heavy-atom topology and is refused when the topology contains hydrogens.
- `prediction_type: eps` is refused with `zero_terminal_snr: true`, where converting the
  noise prediction to `x0` is numerically unstable.
- **Experimental:** `Generative.enhanced.se3_equivariant: true` (SE(3)-equivariant EGNN)
  is not yet validated; keep it `false`.

### 2. Multi-GPU diffusion training and sampling

- `Generative.training.distributed.enabled: true` trains one model with `torchrun` data
  parallelism on the visible GPUs, for either model variant. A memory-mapped coordinate
  cache is built once in `distributed.cache_dir` (required; use host-local storage)
  before the workers start. `distributed.nproc_per_node` defaults to all visible GPUs;
  `training.batch_size` is per GPU and the learning rate is unchanged. The launcher can
  also be run by hand: `python -m tools.diffusion_torchrun --config <effective_config.yaml>`.
- `Generative.inference.num_gpus` (an integer or `auto`) spreads enhanced-model sampling
  and AutoNoise pilot batches over several GPUs. The default, 1, samples on one device.
- A non-finite loss skips that batch on every GPU, as in single-GPU training. A
  `cache_dir` reused across iterations keeps only the current coordinate cache.

### 3. OpenMM + NVIDIA cuPotential MD engine (`Workflow.md_engine: openmm`)

- **New modules:** `tools/openmm_md.py`, `tools/namd_parser.py`, `tools/colvars_eval.py`,
  and the example `examples/0.DEMO_Trp-cage/trpcage.openmm.workflow.yaml`. The `openmm`
  step replaces `namd` (and the optional initial unbiased runs) and writes to
  `<iteration>/openmm/`.
- **Two input modes:** `namd_templates` reuses existing `NAMD_inputs` directories (CHARMM
  `.psf`/`.prm`/`.str`, AMBER `.parm7`, binary `.coor`/`.vel`, `.xsc`, `dcdSelection`,
  `colvars.in`); `native` takes OpenMM XML force fields, serialized `system.xml`/`state.xml`,
  CHARMM, AMBER, and YAML CV definitions.
- **NVIDIA cuPotential (`nv-openmm-plugin`):** folds CHARMM Lorentz-Berthelot
  Lennard-Jones terms into `nv.NonbondedForce` while keeping NBFIX overrides in sparse
  interaction groups, and uses `nv.LangevinMiddleIntegrator` + `nv.MonteCarloBarostat`.
  Non-periodic, vacuum, and CPU runs fall back to stock OpenMM.
- **TMD and analysis compatibility:** linear-ramp `RMSDForce` + `CustomCVForce` with
  NAMD's `TMDk/N` convention, optional hydrogen mass repartitioning
  (`hydrogen_mass_amu`), solute-only DCD export (`dcd_selection`), one worker process per
  GPU slot, and `.colvars.traj` files for RiteWeight computed in Python.
- **Colvars evaluation:** `distance`, `distanceZ`, `angle`, `dihedral`, `rmsd`, `gyration`
  and `coordNum` components follow the Colvars definitions. A colvar using any other
  component or `customFunction` is rejected; Colvars biases are not applied (a warning
  is printed). NAMD's `vdwForceSwitching` is not reproduced: OpenMM switches the
  Lennard-Jones potential instead of the force (a warning is printed).

### 4. Internal coordinates for RiteWeight and VCN (default changed)

- The shared Z-matrix (`vcn/zmatrix.py:get_minimal_internal_coordinates`) is now a
  sequential chain Z-matrix with dihedrals given as sin/cos (`4N-9` features, schema
  `riteweight.sequential_internal_nm_radian_sincos.v2`). The old fixed-anchor coordinates
  placed every atom relative to the first three atoms with raw dihedrals in radians:
  dihedrals wrapped at ±π and flipped by ~π whenever an atom became collinear with the
  anchors (on Trp-cage, 8.7 % of 0.1 ps steps had a dihedral change > 1 rad). Legacy:
  `scheme: fixed_anchor` in both RiteWeight and VCN.
- RiteWeight clusters on standardized features (`riteweight.standardize_features`, default
  true; sin/cos pairs scaled jointly).

### 5. AutoNoise

- **Unequal A/B counts accepted:** two-state AutoNoise used to accept a noise only inside a
  bracket between a significantly A-dominated and a significantly B-dominated scale (B
  fraction tested against 0.5). It now also accepts any verified scale whose B fraction
  among basin samples lies in `[min_state_fraction, 1 - min_state_fraction]`
  (`Generative.autonoise.search.min_state_fraction`, default 0.2), and a scale counts as
  biased only outside that band. `min_state_fraction: 0.5` restores the strict
  equal-count criterion.
- **Named reference states:** `reference.states` maps any number (at least two) of state
  names to a DCD path or `{dcd_path, start, stop, stride}` (zero-based, `stop` exclusive).
  The `state_a`/`state_b` keys still work. Samples between two states are labelled by
  channel; a scale's coverage counts the state pairs with at least
  `search.min_pair_samples` intermediates, and with `search.require_connected_coverage:
  true` (default) only scales whose covered pairs connect every state are recommended.
- `search.initial_scales` replaces the default starting grid (bounds and midpoint) with at
  least three scales inside `bounds`.
- Each calibration also writes `calibration_report.json` and `sample_labels.csv`
  (per-sample region and channel) next to `noise_distribution.png`.

### 6. RiteWeight

- **10-50x faster iterations, same weights:** random-centre Voronoi assignment uses an
  exact KD-tree query on all cores instead of a dense frames x centres distance matrix
  (5.6M frames, k=1000: from ~150 s to a few seconds per iteration). Transition counts
  use `np.bincount`, and the stationary vector of each strongly connected component is a
  direct linear solve (eigendecomposition only as fallback). Results match the previous
  implementation to round-off.
- The stationary distribution uses only clusters that contain segment starts, so empty
  clusters can no longer become absorbing states that capture the eigenvalue-1
  eigenvector. Transient clusters still get zero weight; with several closed classes,
  each keeps its current mass plus the mass it absorbs from transient clusters. With one
  closed class the result equals the previous eigenvector solution. Finite-sum guards
  prevent NaN or collapsed weights.
- `committor_labels.basin_size_B` gives basin B its own half-widths (default: same as
  `basin_size`).
- The diffusion export keeps ligands and nonstandard residues (see upgrade notes).

### 7. Committor slice

- `VCN.slice_clustering.enabled: true` clusters all candidates in the committor window
  (k-means on pairwise distances of `atom_selection`) and keeps the centroid-nearest
  member(s) of each cluster, plus the farthest member with `select_farthest: true`,
  instead of the first `n_targets` frames.

### 8. Workflow, configuration, and packaging

- `Workflow.md_engine` selects `namd` (default) or `openmm`; validation and the
  configuration helper check only the selected engine's settings.
- Optional extras: `pip install ".[openmm]"` (`openmm>=8.4`) and `".[cupotential]"`
  (`nv-openmm-plugin>=0.3.5`).
- Concurrent `--run_step` processes write `effective_config.yaml` through per-process
  temporary files.

## Upgrade notes

- **Runs started with v0.2.0** trained the original diffusion model. Add
  `Generative.variant: original` to continue such a run. Without it, a warm start of the
  enhanced model from an original-model checkpoint stops with a coordinate-contract
  error (the original model's contract has per-axis scales).
- **Internal coordinates:** feature caches from the old schema are recomputed
  automatically (the schema is stored in the cache metadata); VCN models must be
  retrained, or set `RiteWeight.features.internal_zmat.scheme: fixed_anchor` and
  `VCN.zmatrix_scheme: fixed_anchor` together to keep the old coordinates.
- **AutoNoise:** the new search keys change the calibration fingerprint, so an existing
  calibration is redone on resume.
- **RiteWeight diffusion export:** the diffusion topology is now
  `diffusion_training.psf`, and the default `RiteWeight.outputs.diffusion.atomselect: null`
  exports the atoms of the diffusion model's training topology instead of
  `protein and not element H`, which dropped ligands and nonstandard residues such as
  lipidated cysteines. Configurations naming a `.pdb` diffusion topology are rejected.
  Rerun the `riteweight` step of completed iterations before continuing them.

## Validation

The test suite has 230 tests (77 in v0.2.0): 229 pass, and the GPU cuPotential
end-to-end test is skipped when `nv-openmm-plugin` is not installed.

---

# Gen-COMPAS v0.2.0

Gen-COMPAS v0.2.0 is the first release built around the complete iterative
workflow. It brings diffusion sampling, committor learning, molecular dynamics,
RiteWeight analysis, and free-energy estimation into one configurable and
restartable pipeline.

## Highlights

### Integrated iterative workflow

- Run bootstrap iteration 0 and subsequent committor-guided iterations through
  the unified `gen-compas` command or `workflow.py`.
- Execute the full sequence or select a range with `--start-at` and
  `--stop-after`.
- Inspect a resolved schedule before launching expensive calculations with
  `--dry-run`.
- Resume interrupted calculations from atomic per-iteration manifests with
  `--resume`.
- Inspect results between stages with `--stepwise`.
- Run or force one stage with `--run_step` and `--rerun_step`.
- Use iteration-specific diffusion epochs and sampling noise, optional diffusion
  warm starts, and cumulative trajectory inputs.
- Record a complete `effective_config.yaml`, stage status, timestamps, errors,
  and attempt counts for every iteration.

### Configuration GUI and helper

- Create a complete workflow configuration from project defaults.
- Load and expand an existing minimal or complete YAML file.
- Browse for input files and directories, validate required settings, preview
  the resolved configuration, and save it for later workflow execution.
- Add and remove independently editable FEL projection cards instead of editing
  the complete projections list manually.
- Use the installed `gen-compas-config` command interactively or in
  validation/output-only CLI workflows.

### Automated NAMD sampling

- Prepare independent target/protocol job directories from reusable templates.
- Run targeted MD followed by unbiased MD for every selected structure.
- Configure local CPU or GPU commands and concurrent NAMD jobs.
- Optionally include initial unbiased basin simulations in the iteration-0
  bootstrap data.

### RiteWeight and free-energy analysis

- Use a shared feature contract between RiteWeight and the Variational
  Committor Network.
- Construct lagged samples independently inside each source trajectory, avoiding
  artificial transitions between NAMD jobs.
- Preserve transition-origin weights for VCN training while providing symmetric
  start/end `fel_weight` values for equilibrium FEL estimation.
- Generate globally weighted one- and two-dimensional FEL projections in CV
  space.
- Separate the landscape calculation cap (`landscape_F_max`) from each plot's
  display cap (`F_max`); values above the display cap are rendered white while
  full landscape values remain in `.dat` and `.npz` outputs.
- Filter two routine native DCD-plugin messages without hiding other MDTraj
  diagnostics.

### Committor and target-selection improvements

- Keep RiteWeight and VCN internal-coordinate featurization consistent.
- Select committor-slice candidates around `q = 0.5` with configurable width and
  target count.
- Support optional committor-projection plots and stricter target-count checks.

### Examples, packaging, and documentation

- Add complete workflow configurations for Trp-cage, NANMA, trialanine, RBP,
  AAC apo/holo, Vo-domain, and nAChR examples.
- Install `gen-compas`, `gen-compas-workflow`, and `gen-compas-config` entry
  points.
- Document NAMD/Colvars setup, workflow controls, iteration layouts, parameter
  guidance, GUI usage, RiteWeight, and FEL estimation.
- Archive the legacy top-level runner and legacy reweighting/FEL scripts for
  reference.

## Upgrade notes

- The legacy top-level `run.py` interface is archived. Use `gen-compas` or
  `workflow.py`.
- Workflow stages now share the unified YAML schema in `config.yaml` and
  `common/config.py`.
- FEL estimation uses `fel_weight` by default. The legacy `weight` column remains
  the transition-origin weight used by VCN and is retained for compatibility.
- NAMD and Colvars remain external dependencies and are not installed by pip.
  NAMD 3.0.2 or newer is recommended.

## Validation

The release test suite completes with 74 passing tests and 3 environment-dependent
tests skipped.
