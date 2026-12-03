<!DOCTYPE html>
<html lang="en">
<body>

<h1>Gen-COMPAS: Generative committor-guided path sampling for rare events </h1>

<p align="center">
<img src="figures/Gen-COMPAS.png" alt="Gen-COMPAS workflow" width="1000">
</p>

<p>
This repository provides the modular pipeline for <strong>Gen-COMPAS</strong>, the generative committor-guided path-sampling framework introduced in <a href="https://www.nature.com/articles/s41586-026-11025-1">Breaking timescales with generative sampling of conformational transitions</a> (<em>Nature</em>, 2026).
It combines <strong>diffusion models</strong> for protein structure generation with <strong>Variational Committor Networks (VCN)</strong> for reaction coordinate learning, alongside postprocessing tools for clustering, occupancy analysis, and trajectory reweighting.
</p>

<p>
For computing statistical weights and estimating free energy landscapes, please refer to the <strong>Riteweight</strong> method described in:<a href="https://www.pnas.org/doi/10.1073/pnas.2529246123">https://www.pnas.org/doi/10.1073/pnas.2529246123</a> or <a href="https://arxiv.org/html/2401.05597v1">https://arxiv.org/html/2401.05597v1</a>.
</p>

<p>The RiteWeight implementation and its downstream weighted FEL projection are available as stages of <code>workflow.py</code>.</p>

<h2>Overview</h2>

<ul>
<li>The main entry point is a single Python script that dispatches different stages of the workflow based on a YAML configuration file.</li>
<li><code>workflow.py</code> manages cumulative iteration directories and the distinct bootstrap/committor-guided schedules.</li>
<li>You can train models, perform inference, analyze trajectories, and perform reweighting with a unified interface.</li>
<li><strong>Enhanced diffusion by default:</strong> the upgraded vector-geometric, zero-terminal-SNR <em>v</em>-prediction diffusion model (<code>utils/model_v2.py</code> + <code>utils/diffusion_v2.py</code>) is used unless a run config explicitly sets <code>Generative.variant: original</code>, which restores the published SchNet + residue-attention model; every training and sampling log states which one ran. Set <code>Workflow.md_engine: openmm</code> to run parallel TMD + unbiased MD with <strong>OpenMM + NVIDIA cuPotential</strong> directly on existing NAMD inputs or native OpenMM systems.</li>
</ul>

<h2>Workflow Steps</h2>

<table>
<thead>
<tr>
<th>Step Name</th>
<th>Function</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>train_diffusion</code></td>
<td><code>train_diffusion_model()</code></td>
<td>Train a diffusion model for protein structure generation.</td>
</tr>
<tr>
<td><code>autonoise_diffusion</code></td>
<td><code>run_autonoise()</code></td>
<td>Calibrate reverse-diffusion noise from A/intermediate/B pilot distributions before sampling; enabled by <code>Generative.autonoise.enabled</code>.</td>
</tr>
<tr>
<td><code>sample_diffusion</code></td>
<td><code>run_diffusion_inference()</code></td>
<td>Generate new protein conformations using a trained diffusion model.</td>
</tr>
<tr>
<td><code>train_committor</code></td>
<td><code>train_committor_model()</code></td>
<td>Train a Variational Committor Network (VCN) to predict committor probabilities from MD data.</td>
</tr>
<tr>
<td><code>committor_slice</code></td>
<td><code>run_committor_slice()</code></td>
<td>Slice generated structures around the committor transition region.</td>
</tr>
<tr>
<td><code>clustering</code></td>
<td><code>run_clustering()</code></td>
<td>Cluster conformations using k-means and extract representative structures.</td>
</tr>
<tr>
<td><code>occupancy</code></td>
<td><code>add_occupancy()</code></td>
<td>Add hydrogen atoms and set occupancy flags in PDB files for visualization or targeted MD.</td>
</tr>
<tr>
<td><code>namd</code></td>
<td><code>run_namd_workflow()</code></td>
<td>Run parallel targeted MD followed by unbiased MD with CPU or GPU NAMD commands.</td>
</tr>
<tr>
<td><code>openmm</code></td>
<td><code>run_openmm_workflow()</code></td>
<td>Run parallel targeted MD followed by unbiased MD with OpenMM and NVIDIA cuPotential GPU acceleration (selected via <code>Workflow.md_engine: openmm</code>).</td>
</tr>
<tr>
<td><code>riteweight</code></td>
<td><code>run_riteweight()</code></td>
<td>Compute trajectory weights and emit VCN data plus an RMSD-aligned diffusion training trajectory.</td>
</tr>
<tr>
<td><code>fel_estimate</code></td>
<td><code>run_fel_estimate()</code></td>
<td>Project RiteWeight results into weighted 1D or 2D free-energy landscapes.</td>
</tr>
</tbody>
</table>

<h2>Workflow Usage</h2>

<p><strong>Important for new systems:</strong> Use Gen-COMPAS stepwise when setting up a new system. Do not run the full workflow blindly to generate trajectories. Instead, inspect the configuration and dry-run schedule first, then run and check each stage before continuing. In particular, verify generated structures, committor slices, clustering/target selection, TMD behavior, and trajectory diagnostics. This helps catch generation or simulation errors caused by unsuitable parameter choices before they propagate to later calculations.</p>

<h3>Quick Start</h3>

<p>After installation, <code>gen-compas</code> is the primary command. Always inspect the resolved schedule and paths before starting an expensive run:</p>

<pre><code>gen-compas --config /path/to/workflow.yaml --iteration 0 1 2 --dry-run
gen-compas --config /path/to/workflow.yaml --iteration 0 1 2
</code></pre>

<p>A source checkout can also be run without installation. Direct execution works from a different working directory:</p>

<pre><code>python /path/to/Gen-COMPAS/workflow.py \
  --config ./workflow.yaml \
  --iteration 0 1 2
</code></pre>

<p>Relative paths in the YAML file are interpreted from the directory where the command is launched. For reproducible runs, prefer absolute paths for external trajectories, topologies, NAMD templates, and executables.</p>

<h3>Iteration Schedules and Data Flow</h3>

<pre><code>Iteration 0:
  train_diffusion -&gt; [autonoise_diffusion] -&gt; sample_diffusion
  -&gt; clustering -&gt; occupancy
  -&gt; namd -&gt; riteweight -&gt; fel_estimate

Iterations 1+:
  train_diffusion -&gt; train_committor -&gt; [autonoise_diffusion]
  -&gt; sample_diffusion
  -&gt; committor_slice -&gt; occupancy -&gt; namd -&gt; riteweight
  -&gt; fel_estimate
</code></pre>

<p>Iteration 0 trains diffusion from <code>Workflow.initial_diffusion_data</code>, generates and clusters targets, runs TMD followed by unbiased simulations, and produces the first RiteWeight result. Iterations 1 and later use the preceding RiteWeight outputs as diffusion and VCN training data. Their committor-slice stage retains generated frames within <code>0.5 +/- VCN.q_variance</code>, then selects <code>VCN.n_targets</code> number of candidates.</p>

<p><strong>Initial-data prerequisite:</strong> Before iteration 0, run unbiased simulations initialized independently from states A and B, save frames frequently enough to resolve the motion of interest, and combine both trajectories into <code>Workflow.initial_diffusion_data.dcd_path</code>. The DCD and topology must have identical atom counts and ordering. If restart coordinates and velocities are unavailable, initialize from the state structure and temperature, equilibrate, and then collect training frames.</p>

<ul>
<li><code>Workflow.run_initial_unbiased: true</code> prepends <code>initial_unbiased</code> to iteration 0. The <code>initial_unbiased_template</code> files start directly from the configured A/B basin states; these trajectories are added to cumulative RiteWeight input but do not replace <code>initial_diffusion_data</code>.</li>
<li><code>Generative.autonoise.enabled: true</code> includes <code>autonoise_diffusion</code> immediately before <code>sample_diffusion</code> in every iteration. With the default <code>false</code>, the stage is omitted and manual noise selection is unchanged.</li>
<li><code>Workflow.run_fel: false</code> removes <code>fel_estimate</code> from each schedule.</li>
<li><code>Workflow.warm_start_diffusion: true</code> initializes iteration N diffusion weights from iteration N-1 <code>best_model.pt</code>. It also inherits the canonical coordinate reference, ordered topology signature, alignment selection, and normalization constants stored in <code>coordinate_contract.pt</code>. Incompatible atom ordering or bonds stop training before weights are reused. Optimizer, scheduler, and epoch state are not restored.</li>
<li><code>Workflow.isolate_steps: true</code> runs regular stages in clean Python child processes, releasing GPU/native-library state between stages.</li>
</ul>

<p>The requested iteration numbers are the stopping control because no system-independent convergence criterion exists in the code. Inspect the committor slice, pathway/TMD diagnostics, and cumulative FEL before requesting another iteration.</p>

<h3>Controlling a Run</h3>

<pre><code># Continue after an interruption: skip completed stages and restart the failed/running stage
gen-compas --config workflow.yaml --iteration 0 1 2 --resume

# Pause after every successful stage; Enter continues and q stops cleanly
gen-compas --config workflow.yaml --iteration 0 1 2 --stepwise

# Run an inclusive subsection of an iteration
gen-compas --config workflow.yaml --iteration 1 --start-at sample_diffusion
gen-compas --config workflow.yaml --iteration 1 --start-at occupancy --stop-after namd

# Run one incomplete stage, or force a completed stage to run again
gen-compas --config workflow.yaml --iteration 1 --run_step sample_diffusion
gen-compas --config workflow.yaml --iteration 1 --rerun_step sample_diffusion
</code></pre>

<p>Each iteration writes an effective configuration and manifest below <code>Workflow.root_dir</code>. If the process is interrupted, rerun the same iteration list with <code>--resume</code>; completed steps are skipped and the interrupted step is restarted from the beginning of that stage. The manifest is replaced atomically so it remains readable even if the process stops while its status is being updated.</p>

<p>With <code>--stepwise</code>, the workflow pauses after every successfully completed stage so its output can be inspected. Press Enter to continue, or enter <code>q</code> to stop cleanly. A stopped stepwise run can be continued with the same iteration list plus <code>--resume --stepwise</code>.</p>

<p><code>--run_step STEP</code> runs exactly one incomplete stage and skips it if the manifest already says <code>completed</code>. <code>--rerun_step STEP</code> forces that stage to run again and increments its attempt count. Neither command automatically reruns downstream stages. Both can be combined with <code>--stepwise</code> or <code>--dry-run</code>, but not with <code>--start-at</code> or <code>--stop-after</code>. The selected stage must belong to every requested iteration; for example, committor stages cannot run in iteration 0.</p>

<p>Run <code>gen-compas --help</code> to print every accepted step name and the iteration-specific schedules.</p>

<p>When AutoNoise is disabled, sampling noise can be changed by iteration with sparse overrides. Diffusion-training epochs can also be overridden independently. Omitted iterations retain <code>Generative.inference.noise_scale</code> and <code>Generative.training.epochs</code>, respectively:</p>

<pre><code>Workflow:
  root_dir: ./Iterations
  warm_start_diffusion: true
  isolate_steps: true
  iteration_noise_scales:
    0: 10.0
    1: 5.0
    2: 1.5
  iteration_diffusion_epochs:
    0: 50
    1: 10
    2: 10

VCN:
  q_variance: 0.1
  n_targets: 20
  require_n_targets: true
  cvs_to_plot: [CV1, CV2]
  plot_committor_projections: false
</code></pre>

<p><a href="configs/Full.yaml"><code>configs/Full.yaml</code></a> expands <code>config.yaml</code> with all packaged defaults, including advanced AutoNoise settings. Use it to inspect or edit the complete configuration; replace example paths and system-specific basin/projection definitions before running.</p>

<p><code>minimal.yaml</code> contains only system-specific or non-default values. Defaults are loaded from the packaged <a href="configs/README.md"><code>configs/</code></a> directory: top-level fields live in <code>Section.yaml</code> and nested sections in <code>Section.subsection.yaml</code>, including <code>Generative.autonoise.yaml</code>. Explicit run settings override these defaults recursively. The initial unbiased DCD and its matching topology are used only for iteration-0 diffusion training; no RiteWeight or Colvars trajectory is required before that training. The normal <code>Unbiased.A.conf</code>/<code>Unbiased.B.conf</code> templates provide the post-TMD trajectories consumed by the first RiteWeight step.</p>

<p>When <code>Generative.autonoise.enabled</code> is false, <code>Workflow.iteration_noise_scales</code> overrides <code>Generative.inference.noise_scale</code> only for the listed iterations. Likewise, <code>Workflow.iteration_diffusion_epochs</code> overrides <code>Generative.training.epochs</code>; omitted iterations use the Generative fallback values. Set <code>VCN.plot_committor_projections: true</code> only when committor maps on <code>cvs_to_plot</code> should be written during <code>committor_slice</code>.</p>

<p><code>VCN.q_variance</code> sets the half-width of the committor slice around <code>q=0.5</code> and must be between 0 and 0.5. The default <code>0.1</code> selects <code>0.4 &lt;= q &lt;= 0.6</code>. <code>VCN.n_targets</code> is a simple count limit: after this filter, the workflow writes the first N candidate frames in trajectory order. It does not cluster the candidates. With <code>require_n_targets: true</code>, the step fails if fewer than N candidates are available; otherwise, it writes all available candidates.</p>

<h3>Automatic Diffusion Noise Selection</h3>

<p>Enable AutoNoise in the same <code>Generative</code> configuration. It runs for each iteration's trained checkpoint and overrides the noise used by the following <code>sample_diffusion</code> stage. If <code>Workflow.iteration_noise_scales</code> contains any entries, the workflow emits a warning and ignores that mapping while AutoNoise is enabled. The scalar <code>Generative.inference.noise_scale</code> is also replaced by the automatic selection.</p>

<pre><code>Workflow:
  iteration_noise_scales: {}

Generative:
  autonoise:
    enabled: true
    reference:
      state_a: /path/to/state_A.dcd
      state_b: /path/to/state_B.dcd
    search:
      bounds: [0.5, 5.0]
      refine_rounds: 3
      max_samples: 512
    save_dcd: true
</code></pre>

<p>The reference DCDs must contain the full model atom set in the same order as the current iteration's topology, with intact molecules across periodic boundaries. AutoNoise reuses the checkpoint's <code>coordinate_contract.pt</code> for alignment and normalization. By default, representative C-alpha pair distances define the A, intermediate (I), and B regions. Local bond, angle, clash, and chirality defects are diagnostic rather than rejection criteria because the generated structures are proposals for subsequent C-alpha targeted MD. This does not establish physical transition paths or certify all-atom geometry.</p>

<p>The search starts with the noise interval endpoints and midpoint, then performs <code>refine_rounds</code> subdivisions around observed basin switches. It prioritizes intermediate yield and uses diversity to distinguish candidates, followed by additional sampling of the best candidates within the total budget. Multiple noise levels share a GPU batch. The initial Gaussian and complete diffusion schedule remain unchanged; only the reverse-step noise multiplier is calibrated. The first verified recommendation becomes this iteration's scalar sampling noise. No recommendation is treated as a failed workflow stage: sampling stops rather than silently falling back to a manual value.</p>

<p>Reference subsampling, batch sizes, geometry checks, region thresholds, and other advanced settings are centralized in <a href="configs/Generative.autonoise.yaml"><code>configs/Generative.autonoise.yaml</code></a>. Override individual settings under <code>Generative.autonoise</code> when needed; omitted nested values retain their defaults.</p>

<pre><code># Run calibration for an already-trained iteration
gen-compas --config workflow.yaml --iteration 0 --run_step autonoise_diffusion

# Sample using that iteration's saved automatic selection
gen-compas --config workflow.yaml --iteration 0 --run_step sample_diffusion

# Force a new calibration attempt
gen-compas --config workflow.yaml --iteration 0 --rerun_step autonoise_diffusion
</code></pre>

<p>The selected value is stored in the existing <code>effective_config.yaml</code> and <code>workflow_manifest.json</code>, so it survives isolated child processes and resumed invocations. A selection is tied to the iteration, checkpoint, coordinate contract, reference inputs, and calibration settings. On resume, a stale completed calibration is rerun; starting directly at sampling without a current completed calibration produces an error instructing you to run <code>autonoise_diffusion</code>.</p>

<p>Retraining with AutoNoise enabled invalidates calibration and its downstream stages. Recalibration marks sampling and later stages pending. A single-step command still executes only the requested stage; a subsequent <code>--resume</code> executes the pending stages. Each calibration attempt uses a fresh <code>autonoise/attempt_001/</code>, <code>attempt_002/</code>, etc., preserving earlier plots and DCDs during retries.</p>

<p>Each attempt produces only <code>noise_distribution.png</code> and, when <code>save_dcd: true</code>, one full-atom <code>noise_&lt;value&gt;.dcd</code> per tested noise. The figure shows A/I/B fractions, total and intermediate counts, and the recommended value; excluded samples appear in gray. Read the DCDs with the existing <code>Generative.data.topology_path</code>. No additional CSV, NPZ, selection YAML, or topology copy is written. With <code>save_dcd: false</code>, only the figure is saved.</p>

<h3>Iteration Output Layout</h3>

<pre><code>Iterations/
  0th.Iteration/
    effective_config.yaml
    workflow_manifest.json
    models/diffusion/
    autonoise/attempt_001/  # when enabled: calibration_report.json, sample_labels.csv, noise_distribution.png, optional DCDs
    generated/
    cluster_targets/
    targets/
    namd/                   # openmm/ with Workflow.md_engine: openmm
    riteweight/
  1st.Iteration/
    models/diffusion/
    models/vcn/
    autonoise/attempt_001/  # independent calibration for this iteration
    generated/
    committor_slice/
    targets/
    namd/
    riteweight/
</code></pre>

<p><code>effective_config.yaml</code> is the fully resolved per-iteration configuration used by every stage. <code>workflow_manifest.json</code> records stage status, timestamps, errors, and attempt counts and is the source of truth for <code>--resume</code>, <code>--run_step</code>, and <code>--rerun_step</code>.</p>

<h3>Run a Specific Step</h3>

<pre><code>gen-compas --config &lt;PATH_TO_CONFIG&gt; --iteration &lt;N&gt; --run_step &lt;STEP_NAME&gt;
</code></pre>

<p>RiteWeight and FEL projection use the corresponding sections in the unified <code>config.yaml</code>:</p>

<pre><code>gen-compas --config workflow.yaml --iteration 1 --run_step riteweight
gen-compas --config workflow.yaml --iteration 1 --run_step fel_estimate
gen-compas --config workflow.yaml --iteration 1 --run_step namd
gen-compas --config workflow.yaml --iteration 1 --run_step autonoise_diffusion
gen-compas --config workflow.yaml --iteration 1 --run_step sample_diffusion
</code></pre>

<p>VCN training and committor slicing use the same internal-coordinate implementation as RiteWeight. By default this is a sequential chain Z-matrix along the selected atoms (distances in nm, angles in rad, every dihedral as its sine and cosine), which is continuous across ±π and free of the fixed-anchor collinearity singularity. The legacy fixed-anchor coordinates are used only when <code>RiteWeight.features.internal_zmat.scheme: fixed_anchor</code> and <code>VCN.zmatrix_scheme: fixed_anchor</code> are both set. RiteWeight standardizes the features (sin/cos pairs jointly) before its cluster partition. The workflow validates the atom selection and feature settings before either VCN step runs.</p>

<p><strong>Available <code>&lt;STEP_NAME&gt;</code> options:</strong></p>
<ul>
<li><code>train_diffusion</code></li>
<li><code>autonoise_diffusion</code> (when enabled)</li>
<li><code>sample_diffusion</code></li>
<li><code>train_committor</code></li>
<li><code>committor_slice</code></li>
<li><code>clustering</code></li>
<li><code>occupancy</code></li>
<li><code>namd</code></li>
<li><code>openmm</code></li>
<li><code>riteweight</code></li>
<li><code>fel_estimate</code></li>
</ul>

<p><code>clustering</code> belongs to iteration 0, while <code>train_committor</code> and <code>committor_slice</code> belong to iterations 1 and later. <code>autonoise_diffusion</code> is available only when <code>Generative.autonoise.enabled</code> is true. <code>fel_estimate</code> is available only when <code>Workflow.run_fel</code> is enabled. Invalid iteration/step combinations produce a command-line error before the stage starts.</p>

<h2 id="configuration-file-configyaml">Configuration File (config.yaml)</h2>

<p>
All parameters for model training, inference, and analysis are specified in a single YAML file.
Below is a summary of each section.
</p>

<h3>Generating a YAML File with the GUI</h3>

<p>The Gen-COMPAS configuration GUI can be used to create the YAML file for subsequent calculations. It can generate a complete configuration from scratch or load an existing minimal/complete YAML, guide the user through the supported sections, browse for input files and directories, validate essential inputs, preview the result, and save the final YAML. The saved file is then passed to the workflow with <code>gen-compas --config &lt;CONFIG.yaml&gt;</code>.</p>

<pre><code># Launch the interactive configuration helper
gen-compas-config

# Generate a complete YAML from an existing minimal configuration
gen-compas-config --config minimal.yaml --output complete.workflow.yaml

# Validate a generated or edited YAML without running calculations
gen-compas-config --config complete.workflow.yaml --validate-only
</code></pre>

<p>Tkinter is required for the interactive GUI. Lists and sparse iteration overrides should be entered using standard YAML syntax. The GUI is intended to simplify configuration generation; users should still inspect the generated YAML and perform a dry run before starting expensive calculations.</p>

<h3>Workflow Orchestration (Workflow)</h3>

<ul>
<li><strong>root_dir:</strong> Parent directory for ordinal iteration folders.</li>
<li><strong>initial_diffusion_data:</strong> DCD and matching topology used to train iteration 0 diffusion.</li>
<li><strong>initial_data_folders:</strong> Optional existing NAMD result folders included in cumulative RiteWeight input.</li>
<li><strong>run_initial_unbiased, run_fel, warm_start_diffusion, isolate_steps:</strong> Optional schedule and runtime controls.</li>
<li><strong>iteration_noise_scales, iteration_diffusion_epochs:</strong> Sparse per-iteration overrides.</li>
</ul>

<p>The workflow derives managed input/output paths for all stages and writes them to each iteration's <code>effective_config.yaml</code>. The generated <code>Workflow.runtime</code> subsection is internal and should not be added manually.</p>

<h3>1. Generative Model (Generative)</h3>

<p>Train or sample from a diffusion model that learns to generate protein structures.</p>

<p><strong>Key subsections:</strong></p>
<ul>
<li><strong>data:</strong> Input trajectory and topology paths.</li>
<li><strong>coordinate_contract:</strong> Canonical reference, topology validation, alignment selection, and fixed warm-start normalization. Managed workflows resolve <code>source</code> automatically.</li>
<li><strong>model:</strong> Local SchNet/residue-attention parameters plus the hierarchical segment graph. Atom k-NN and residue attention operate within topology chains; complete segment layers exchange distance/displacement-aware context between chains even when they are spatially separated.</li>
<li><strong>diffusion:</strong> Diffusion model hyperparameters (timesteps, beta schedule).</li>
<li><strong>Multi-molecule inputs:</strong> Segment identity is the topology chain index, not an inferred bond-connected molecule or PSF segid. Put interacting entities in distinct topology chains and keep them together in every training frame and export selection. Residue embeddings encode fixed topology indices, not pretrained sequence embeddings. Segment geometry is computed from noisy, normalized coordinates at every denoising step. Old checkpoints can initialize training, but sampling requires all new segment parameters to have been trained.</li>
<li><strong>Scope:</strong> This model generates joint configurations for a fixed topology. Diffusion timesteps are denoising steps, not physical time or an unbound-to-bound reaction coordinate. Learning binding configurations requires representative joint training data; the architecture alone does not establish transition kinetics or a physical binding pathway. Coordinate alignment applies one rigid transform to the full complex, preserving inter-chain placement before normalization.</li>
<li><strong>training:</strong> Optimization and logging parameters.</li>
<li><strong>inference:</strong> Sampling configuration (checkpoint, output, batch size, etc.).</li>
<li><strong>autonoise:</strong> Optional per-iteration calibration before sampling. Common settings are <code>enabled</code>, A/B reference paths, <code>search.bounds</code>, <code>search.refine_rounds</code>, <code>search.max_samples</code>, and <code>save_dcd</code>. Output paths are managed by the workflow.</li>
</ul>

<p><code>Generative.data.alignment_atomselect</code> defaults to <code>all</code>. Alignment is completed before mean/std construction, so the saved normalization tensors and the coordinates seen during training are derived from the same aligned trajectory.</p>

<p><strong>Enhanced diffusion (default):</strong> Without a <code>Generative.variant</code> key the workflow uses the upgraded pipeline (<code>utils/model_v2.py</code>, <code>utils/diffusion_v2.py</code>, <code>common/diffusion_v2_train.py</code>, <code>common/diffusion_v2_sample.py</code>) configured under <code>Generative.enhanced</code>. The published SchNet + residue-attention model is still available, unchanged, by adding <code>variant: original</code> under <code>Generative</code>:</p>

<ul>
<li><strong>Architecture:</strong> Vector-Geometric Hierarchical Atom-GNN with Gaussian RBF distance expansions, explicit 1-2/1-3 covalent edge types, vectorized batched k-NN (with automatic row chunking for large complexes <code>N &gt; 2048</code>), AdaLN-Zero time conditioning, and interleaved Pair-Biased Residue Transformer blocks. An SE(3)-equivariant EGNN mode (<code>se3_equivariant: true</code>) is experimental and not yet validated; keep it <code>false</code>.</li>
<li><strong>Diffusion &amp; physics-aware losses:</strong> Isotropic 3D scalar normalization (avoiding per-axis distortion), true zero-terminal-SNR cosine schedule, zero-CoM <em>v</em>-prediction with floored Min-SNR-&gamma; weighting, and SNR-gated covalent bond-length, 1-3 angle, local pairwise distance, and steric-clash hinge losses.</li>
<li><strong>Training &amp; sampling stability:</strong> Exponential Moving Average (EMA) weights, held-out validation split for <code>best_model.pt</code>, and native BF16 autocast on Ampere/Hopper/Blackwell GPUs. Sampling supports fast DDIM/DDPM/Heun samplers (default 50 steps) with spherical variance-preserving collective exploration (<code>noise_schedule_mode: annealed</code>) during global fold decisions followed by a deterministic refinement tail with Tweedie <code>x0</code> readout, optional analytical local stereochemistry projection (<code>geometry_refinement: true</code>, &lt;0.05 &Aring; C&alpha; shift), SO(3) Kabsch alignment, and automatic structural diagnostics saved to <code>generation_diagnostics.json</code>.</li>
<li><strong>Chirality guidance (optional):</strong> <code>chirality_guidance: true</code> rotates side chains with an inverted C&alpha; centre about C&alpha; onto the L configuration in the predicted <code>x0</code> during the late sampling steps (<code>t/T &le; chirality_guidance_start</code>); <code>chirality_guidance_final: true</code> also applies it to the final readout. Both are off by default, and guidance requires a heavy-atom topology.</li>
<li><strong>Multi-GPU:</strong> <code>Generative.training.distributed.enabled: true</code> trains one model with <code>torchrun</code> data parallelism on the visible GPUs (either model variant). It needs <code>distributed.cache_dir</code>, a host-local directory where one memory-mapped coordinate cache is built before the workers start; <code>distributed.nproc_per_node</code> defaults to all visible GPUs, and <code>training.batch_size</code> is per GPU. <code>Generative.inference.num_gpus</code> (an integer or <code>auto</code>) spreads enhanced-model sampling and AutoNoise pilot batches across GPUs.</li>
</ul>

<pre><code>Generative:
  enhanced:
    prediction_type: "v"              # "v", "x0", "x0_skip", or "eps"
    zero_terminal_snr: true
    se3_equivariant: false            # experimental, not validated
    use_bf16: true
    sampler: "ddim"                   # "ddim", "ddpm", or "heun"
    sampling_steps: 50
    noise_schedule_mode: "annealed"   # collective exploration + deterministic tail
    geometry_refinement: true         # analytical 1-2 bond + steric clash projection
</code></pre>

<h3>2. Variational Committor Network (VCN)</h3>

<p>Train and evaluate a committor model to predict transition probabilities between states A and B.</p>

<p><strong>Key fields:</strong></p>
<ul>
<li><strong>sampling_path, topfile, atomselect:</strong> Input trajectory data.</li>
<li><strong>epochs, learning_rate, num_layers, num_nodes:</strong> Training hyperparameters.</li>
<li><strong>gendcdfile, model_fn, slice_dir:</strong> For slicing generated trajectories by committor values.</li>
<li><strong>cvs_to_plot:</strong> For visualization (2D or 3D plots).</li>
<li><strong>plot_committor_projections:</strong> Set to <code>true</code> to write committor maps during the workflow; the default is <code>false</code>.</li>
</ul>

<h3>3. Clustering (Clustering)</h3>

<p>Cluster conformations based on atomic coordinates and extract representative structures.</p>

<p><strong>Parameters include:</strong></p>
<ul>
<li><strong>n_clusters:</strong> Number of clusters (or auto-detected if null).</li>
<li><strong>n_per_cluster:</strong> Frames per cluster to output.</li>
<li><strong>select_farthest:</strong> Include both closest and farthest structures from centroids.</li>
</ul>

<h3>4. Occupancy (Occupancy)</h3>

<p>Set atom occupancies or add hydrogens in PDB files.</p>

<p><strong>Parameters include:</strong></p>
<ul>
<li><strong>pdb_dir:</strong> Workflow-managed generated target PDBs, normally without hydrogen atoms.</li>
<li><strong>topology_file, pdb_file:</strong> Matching reference topology and coordinate PDB that include hydrogen atoms and supply the complete atom set.</li>
<li><strong>add_hydrogens:</strong> Whether to reconstruct the complete atom set, including hydrogens, before writing target PDB files.</li>
<li><strong>selection:</strong> MDTraj selection for atoms assigned occupancy 1; unselected atoms remain in the output PDB with occupancy 0.</li>
</ul>

<h3>5. NAMD Sampling (NAMD)</h3>

<p>Copy a NAMD template directory for every target/protocol pair, replace the TMD force constant and target PDB, then run TMD followed by unbiased MD. Independent jobs can run concurrently with configurable CPU or GPU commands.</p>

<p><strong>Key options:</strong></p>
<ul>
<li><strong>namd_path, template_path:</strong> NAMD executable and reusable input directory.</li>
<li><strong>tmd_force_constant:</strong> Value inserted into the active <code>TMDk</code> directive.</li>
<li><strong>protocols:</strong> Initial-unbiased, TMD, and post-TMD unbiased templates for states A and B.</li>
<li><strong>execution:</strong> Parallel-job limit, CPU/GPU mode, device slots, threads, and command templates.</li>
</ul>

<p>TMD templates may use <code>{{TMD_FORCE_CONSTANT}}</code> and <code>{{TARGET_PDB}}</code>. The runner also replaces active <code>TMDk</code> and <code>TMDFile</code> directives directly, so the existing example templates work without conversion.</p>

<h3>5b. OpenMM + NVIDIA cuPotential Sampling (OpenMM)</h3>

<p>Set <code>Workflow.md_engine: openmm</code> to replace the <code>namd</code> stage (and optional <code>initial_unbiased</code> stage) with OpenMM accelerated by <strong>NVIDIA cuPotential</strong> (<code>nv-openmm-plugin</code>) on NVIDIA GPUs (including Hopper and Blackwell). Each target/protocol job runs in an isolated Python worker process pinned to its assigned GPU slot (<code>tools/openmm_md.py</code>), performs linear-ramp targeted MD via <code>RMSDForce</code> + <code>CustomCVForce</code> (matching NAMD's <code>TMDk/N</code> per-atom convention by default), continues seamlessly into unbiased MD, and evaluates collective variables in pure Python (<code>tools/colvars_eval.py</code>) to emit RiteWeight-compatible <code>.colvars.traj</code> files.</p>

<p><strong>Key capabilities:</strong></p>
<ul>
<li><strong>Two input modes:</strong>
  <ul>
  <li><code>input_mode: namd_templates</code> directly reuses existing <code>NAMD_inputs</code> directories via <code>tools/namd_parser.py</code> (CHARMM <code>.psf</code>/<code>.prm</code>/<code>.str</code>, AMBER <code>.parm7</code>, binary <code>.coor</code>/<code>.vel</code>, <code>.xsc</code>, <code>dcdSelection</code>, and <code>colvars.in</code>).</li>
  <li><code>input_mode: native</code> supports OpenMM XML force fields, pre-serialized <code>system.xml</code>/<code>state.xml</code>, CHARMM, AMBER, and declarative YAML CV definitions.</li>
  </ul>
</li>
<li><strong>cuPotential optimization:</strong> Automatically folds CHARMM standard Lorentz-Berthelot Lennard-Jones interactions into <code>nv.NonbondedForce</code> while preserving exact NBFIX overrides in sparse interaction groups, and uses <code>nv.LangevinMiddleIntegrator</code> and <code>nv.MonteCarloBarostat</code>. Automatically falls back to stock OpenMM for non-periodic/vacuum systems or CPU execution when <code>cupotential.fallback_to_stock: true</code>.</li>
<li><strong>Optional HMR, solute DCDs &amp; multi-GPU execution:</strong> Supports hydrogen mass repartitioning (<code>simulation.hydrogen_mass_amu</code>) for 4 fs timesteps, MDTraj-based solute-only unbiased DCD export (<code>simulation.dcd_selection</code>), fast symlink staging (<code>template_copy_mode: symlink_subdirs</code>), and concurrent workers across GPU device slots (<code>execution.gpu.devices</code>, compatible with NVIDIA CUDA MPS for multi-job packing per GPU).</li>
</ul>

<p><strong>Differences from NAMD:</strong> the Colvars evaluator implements <code>distance</code>, <code>distanceZ</code>, <code>angle</code>, <code>dihedral</code>, <code>rmsd</code>, <code>gyration</code>, and <code>coordNum</code>; a colvar using any other component or <code>customFunction</code> is rejected, and Colvars biases are ignored with a warning. With <code>vdwForceSwitching on</code>, OpenMM switches the Lennard-Jones potential rather than the force, which can matter for CHARMM lipids; a warning is printed.</p>

<pre><code>Workflow:
  md_engine: "openmm"

OpenMM:
  input_mode: "namd_templates"        # or "native"
  template_path: "./NAMD_inputs"
  tmd_force_constant: 100.0
  tmd_force_constant_mode: "per_atom" # matches NAMD TMDk/N convention
  cupotential:
    enabled: true
    fallback_to_stock: true
    fold_charmm_lj: true
  platform:
    name: "CUDA"
    precision: "mixed"
  simulation:
    dcd_selection: "protein and not element H"
    dcd_selection_filename: "Unbiased.noh.{protocol}.dcd"
  execution:
    device: "gpu"
    parallel_jobs: 2
    gpu:
      devices: ["0", "1"]
</code></pre>

<p>See <code>examples/0.DEMO_Trp-cage/trpcage.openmm.workflow.yaml</code> for a complete drop-in example reusing the Trp-cage CHARMM36m inputs:</p>

<pre><code>cd examples/0.DEMO_Trp-cage
gen-compas --config trpcage.openmm.workflow.yaml --iteration 0 1 2 --dry-run
gen-compas --config trpcage.openmm.workflow.yaml --iteration 0 1 2 --stepwise
</code></pre>

<h3>6. RiteWeight (RiteWeight)</h3>

<p>
Compute statistical weights and aligned training artifacts using the
<strong>RiteWeight</strong> method described in the paper linked above.
</p>

<p><strong>Key options:</strong></p>
<ul>
<li><strong>io:</strong> Topology, output directory, and trajectory stride.</li>
<li><strong>features:</strong> Distance or internal-Z-matrix features, with optional caching.</li>
<li><strong>riteweight:</strong> Cluster count, lag, iteration, convergence, and random-seed controls.</li>
<li><strong>colvars:</strong> CV retention and optional periodic encodings.</li>
<li><strong>outputs:</strong> Torch VCN table and selected DCD/PSF files for diffusion training.</li>
</ul>

<p>The diffusion export must contain the same atoms as the diffusion model, including ligands and nonstandard residues such as lipidated cysteines. In a workflow, <code>RiteWeight.outputs.diffusion.reference_topology</code> is set to the iteration's diffusion training topology, which is <code>Workflow.initial_diffusion_data.topology_path</code> in iteration 0. With the default <code>atomselect: null</code>, its atoms are located in <code>RiteWeight.io.topology</code> by segment ID, residue number, and atom name, and the reference topology itself is written as <code>diffusion_training.psf</code>, so every iteration keeps the iteration-0 residue names and bonds required by the coordinate contract. An explicit <code>atomselect</code> must select exactly those atoms in the same order. The topology must be a PSF: PDB keeps only three residue-name characters, so a residue such as CYSP would reload as CYS without its lipid-tail bonds.</p>

<p>In a managed workflow, the diffusion export is aligned to the current model's inherited <code>canonical_reference.pdb</code>, rather than to the first frame of each newly collected dataset. Only its coordinates are used; its atoms follow the model topology. One rigid transform is applied to the complete selected complex, preserving relative segment placement.</p>

<p>RiteWeight records a numeric trajectory identifier and frame number in its VCN table. Lagged VCN samples are formed independently within each source trajectory, never across NAMD/OpenMM-job boundaries. Its stationary-distribution solver (<code>stationary_distribution()</code>) also detects empty Voronoi clusters and reducible Markov components via strongly connected components, preventing dead self-loops or transient sinks from producing NaN or collapsed weights.</p>

<h3>7. Weighted FEL Projection (FEL_estimate)</h3>

<p>Build one or more weighted 1D/2D free-energy projections directly from the RiteWeight Torch or CSV table.</p>

<p>RiteWeight writes two distinct frame-weight columns. <code>transition_weight</code>
(also retained as the backward-compatible <code>weight</code> column) assigns each
lagged segment weight to its origin and is used by VCN training.
<code>fel_weight</code> assigns half of each segment weight to its origin and half
to its endpoint. This time-symmetric marginal includes the final lagged frames of
every trajectory and is the default for FEL projections.</p>

<p><code>FEL_estimate.landscape_F_max</code> is the high free-energy cap used
when filling unsampled bins and smoothing the landscape. A projection's
<code>F_max</code> controls only the PNG display range; the <code>.dat</code>
and <code>.npz</code> outputs retain the landscape calculated with the higher
cap.</p>

<h2>Practical Guidance for Parameter Tuning</h2>

<p>
The hyperparameters provided in the configuration file and manuscript should be treated as empirically validated settings for the systems studied here, rather than universal constants. In practice, most machine-learning hyperparameters were not tuned separately for each system. For the complex systems considered in this work, we used the same generative-model architecture, optimizer settings, training protocol, and diffusion-related hyperparameters across applications. The batch size was adjusted only when required by GPU memory limitations. The exact values used for each application are reported in the corresponding configuration files and in the manuscript.
</p>

<p>
For the Variational Committor Network (VCN), the lag time <code>tau</code> is only weakly sensitive within a broad physically meaningful range. Training is mainly affected when <code>tau</code> is chosen at pathological limits. If <code>tau</code> is too short, for example on the order of approximately 1 fs, the data may retain non-Markovian vibrational correlations. If <code>tau</code> is too long, for example on the order of approximately 1 ns, transition-region correlations may be largely lost and the training statistics can deteriorate. Between these limits, the learned committor is only weakly affected by the precise choice of <code>tau</code>. The values used in the present applications are provided in the example configuration files and in the manuscript.
</p>

<p>
The parameters that require the most practical attention are the targeted molecular dynamics (TMD) force constant and the noise level used during generative sampling. The TMD force constant should be large enough to reduce the RMSD to the generated target over the chosen TMD duration, but not so large that it produces abrupt structural distortions or unstable forces. We recommend choosing this parameter by inspecting the initial and final RMSD distributions, especially the first and final 2% of each TMD trajectory. A useful setting should produce a clear decrease in the final RMSD while maintaining structurally plausible trajectories.
</p>

<p>
The useful noise range depends on the diffusion model. For the default enhanced model, values up to <code>1</code> give ordinary stochastic sampling and values above <code>1</code> add residue-correlated collective exploration; useful values are roughly <code>0.5</code>–<code>3</code> (default <code>1.5</code>), and much larger values mostly produce outliers. For the original model (<code>Generative.variant: original</code>) we recommend the approximate range <code>0</code>–<code>50</code>: larger values can be useful during the initial iterations, especially when the available trajectories are short or sparse, because they increase the diversity of generated intermediates; after additional transition data have been accumulated, smaller values, typically <code>0</code>–<code>2</code>, are usually sufficient.
</p>

<p>
Changing the reverse sampling noise can alter basin occupancy and intermediate yield, and the dependence need not be monotonic. AutoNoise measures these changes with pilot samples instead of assuming that larger noise always improves exploration. In all cases, the final acceptance criterion should not be the generative loss alone, but the downstream molecular dynamics diagnostics, including TMD convergence, bidirectional committor consistency, shooting validation where feasible, and reproducibility across independent Gen-COMPAS runs.
</p>

<h2>Dependencies</h2>

<p><strong>Core requirements:</strong></p>
<ul>
<li>Python &gt;= 3.9</li>
<li>PyTorch &gt;= 2.0</li>
<li>MDTraj, MDAnalysis</li>
<li>NumPy, SciPy, scikit-learn, pandas, matplotlib</li>
<li>PyYAML, tqdm, tensorboard</li>
</ul>

<p><strong>External / optional simulation requirements (choose NAMD or OpenMM):</strong></p>
<ul>
<li><strong>NAMD (default):</strong> NAMD with the bundled Colvars module. NAMD 3.0.2 or newer is recommended because 3.0.2 includes important Colvars fixes.</li>
<li><strong>OpenMM + NVIDIA cuPotential (optional, <code>Workflow.md_engine: openmm</code>):</strong> <code>openmm&gt;=8.4</code> and (for NVIDIA GPU acceleration) <code>nv-openmm-plugin&gt;=0.3.5</code> (NVIDIA cuPotential).</li>
</ul>

<h2>Gen-COMPAS Installation Guide</h2>

<p>Gen-COMPAS requires Python 3.9 or newer. A fresh environment is strongly recommended because PyTorch, MDTraj, MDAnalysis, and their compiled dependencies must be mutually compatible. NAMD and Colvars are external applications: pip does not install them, so <code>NAMD.namd_path</code> and the NAMD template files must be supplied separately.</p>

<h3>Install NAMD and Colvars</h3>

<p>Download a precompiled NAMD build for the target CPU/GPU platform from the <a href="https://www.ks.uiuc.edu/Development/Download/download.cgi?PackageName=NAMD">official NAMD download page</a>, accept the NAMD license, and extract the archive. Colvars is included in NAMD and does not require a separate installation. The workflow expects templates that enable it with <code>colvars on</code> and point to a configuration file with <code>colvarsConfig</code>.</p>

<p>Either add the directory containing <code>namd3</code> to <code>PATH</code>, or configure its absolute path in the workflow YAML:</p>

<pre><code>NAMD:
  namd_path: /absolute/path/to/NAMD/namd3
  template_path: /absolute/path/to/NAMD_inputs
</code></pre>

<p>Confirm that the binary is executable before starting the workflow:</p>

<pre><code>test -x /absolute/path/to/NAMD/namd3 &amp;&amp; echo "NAMD executable found"
</code></pre>

<p>On a local multicore workstation, NAMD runs configuration files as <code>namd3 +p&lt;threads&gt; &lt;configfile&gt;</code>. Gen-COMPAS builds this command from <code>NAMD.execution</code>; cluster-specific NAMD/Charm++ launch commands can be supplied there when needed. See the <a href="https://www.ks.uiuc.edu/Research/namd/3.0.2/ug/node93.html">official NAMD workstation instructions</a> and the <a href="https://colvars.github.io/">Colvars documentation</a> for platform and configuration details.</p>

<h3>Recommended Conda Installation</h3>

<p>The repository is tested with Python 3.12. On Linux, installing the C/C++ runtime libraries from conda-forge avoids common MDAnalysis and scientific-stack loader errors:</p>

<p>If a specific CUDA-enabled PyTorch build is required, install the appropriate PyTorch build for the machine before running <code>python -m pip install .</code>; Gen-COMPAS requires <code>torch&gt;=2.0</code> but does not select a CUDA toolkit build on the user's behalf.</p>

<pre><code>conda create -n gen-compas -c conda-forge \
  python=3.12 libstdcxx-ng libgcc-ng pip -y
conda activate gen-compas

git clone https://github.com/Tangcyu/Gen-COMPAS.git
cd Gen-COMPAS
python -m pip install .
</code></pre>

<p>For development, use an editable installation so source changes are immediately visible:</p>

<pre><code>python -m pip install -e .
</code></pre>

<h3>Optional: Install OpenMM and NVIDIA cuPotential</h3>

<p>To use <code>Workflow.md_engine: openmm</code>, install OpenMM (and optionally NVIDIA cuPotential for GPU acceleration) in the same environment:</p>

<pre><code># Install OpenMM from conda-forge (recommended on Linux)
conda install -n gen-compas -c conda-forge "openmm&gt;=8.4" -y

# Install Gen-COMPAS with OpenMM + NVIDIA cuPotential optional extras
python -m pip install ".[openmm,cupotential]"
</code></pre>

<p>If NVIDIA cuPotential (<code>nv-openmm-plugin</code>) is unavailable on your machine, install only <code>.[openmm]</code> (or set <code>OpenMM.cupotential.enabled: false</code>); OpenMM will still run on CUDA, OpenCL, or CPU.</p>

<h3>Standard Virtual-Environment Installation</h3>

<pre><code>python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
</code></pre>

<p>Gen-COMPAS does not require <code>torch-scatter</code>; scatter-mean operations use native PyTorch.</p>

<h3>Installed Commands</h3>

<p>Installation creates <code>gen-compas</code> as the primary workflow command. <code>gen-compas-workflow</code> is an equivalent alias. The legacy top-level <code>run.py</code> interface is archived and is not installed.</p>

<pre><code>gen-compas --help
gen-compas --config /path/to/workflow.yaml --iteration 0 1 2 --dry-run
gen-compas --config /path/to/workflow.yaml --iteration 0 1 2
</code></pre>

<h3>Graphical Configuration Helper</h3>

<p>An optional graphical configuration helper is installed with Gen-COMPAS and can be used to generate YAML files for later workflow calculations. See <a href="#configuration-file-configyaml">Configuration File (config.yaml)</a> for its usage and validation options.</p>

<pre><code>gen-compas-config
</code></pre>

<h3>Verify the Installation</h3>

<pre><code>python -c "import torch, mdtraj, MDAnalysis; print('scientific stack ok')"
python -c "import workflow, common.runner; print('Gen-COMPAS import ok')"
python -c "import openmm; print('OpenMM', openmm.__version__)"   # if OpenMM is installed
gen-compas --help
</code></pre>

<p>The help output should list <code>--run_step</code>, <code>--rerun_step</code>, all valid step names (including <code>openmm</code>), and both iteration schedules. To run the test suite (GPU cuPotential tests automatically skip when no CUDA GPU is available):</p>

<pre><code>pytest -q
</code></pre>

<h3>Run Directly from a Source Checkout</h3>

<p>Installation is recommended, but the workflow can be executed directly with the same environment. The path to <code>workflow.py</code> may be relative or absolute, and the command may be launched from a separate simulation directory:</p>

<pre><code>python /path/to/Gen-COMPAS/workflow.py \
  --config ./trpcage.workflow.yaml \
  --iteration 0 \
  --stepwise
</code></pre>

<p>Isolated stages automatically make the sibling Gen-COMPAS packages discoverable without changing the caller's working directory.</p>

<h3>Troubleshooting and Wheel Installation</h3>

<p>If an existing conda environment reports a <code>CXXABI</code> or <code>libstdc++.so.6</code> error, update the conda-forge runtime libraries:</p>

<pre><code>conda install -n gen-compas -c conda-forge libstdcxx-ng libgcc-ng -y
</code></pre>

<p>To build and install a wheel locally:</p>

<pre><code>python -m pip wheel --no-deps . -w dist
python -m pip install dist/Gen_COMPAS-*.whl
</code></pre>

<hr/>

<h2>Demo</h2>

<p>The initial training data for the Trp-cage fast-folding protein is located at:</p>

<pre><code>example/0.DEMO_Trp-cage/Dataset/
</code></pre>

<p>On an NVIDIA L40s GPU:</p>

<ul>
<li>Training the diffusion model for 50 epochs takes approximately <strong>5 minutes</strong>, producing PyTorch checkpoints (.pt).</li>
<li>Generating 1,000 structures (.pdb format) using batch size 200 takes approximately <strong>1 minute</strong>.</li>
</ul>

<hr/>

<h2>Reproducibility</h2>

<p>
The <code>example/</code> folder contains all molecular dynamics input files used in the paper, prepared for the NAMD and Colvars software packages. These include:
</p>

<ul>
<li>Topologies, coordinates, velocities, and periodic boxes</li>
<li>Force field parameter files</li>
<li>Systems for NANMA, Tri-alanine, Trp-cage, RBP, and AAC</li>
</ul>

<p>
Running the complete Gen-COMPAS workflow on these inputs will reproduce the results presented in the manuscript.
</p>

</body>
</html>
