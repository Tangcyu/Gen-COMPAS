"""Multi-GPU sampling for the enhanced (v2) diffusion model.

Enabled with ``Generative.inference.num_gpus`` (an integer > 1, or ``"auto"`` for every
visible CUDA device). One spawned worker per GPU loads its own copy of the model once and
then serves requests, so both AutoNoise calibration and the ``sample_diffusion`` stage
are spread over the GPUs.

* AutoNoise (``mixed_noise``): requests are cut into the same per-scale chunks that
  ``generate_mixed_noise_v2`` would build on a single GPU and the chunks are dealt out to
  the workers. Each chunk's random stream depends only on the AutoNoise seed and its
  sample IDs, so the result matches the single-GPU run (unless a worker hits an OOM
  retry, which changes its chunking).
* Sampling (``sample``): ``num_samples`` is split evenly; worker ``r`` seeds torch with
  ``seed + r`` so the shards are independent (a freshly spawned process otherwise starts
  every worker from the same default torch seed and would duplicate structures).
"""

from __future__ import annotations

import os
import traceback
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from utils.logger import get_logger

logger = get_logger(__name__)


def sampling_devices(generative: Mapping[str, Any]) -> Optional[List[str]]:
    """CUDA devices for multi-GPU sampling, or ``None`` for the single-device path."""
    value = (generative.get("inference") or {}).get("num_gpus", 1)
    if value in (None, 1, "1"):
        return None
    if not torch.cuda.is_available():
        logger.warning("Generative.inference.num_gpus=%s but CUDA is unavailable; sampling on one device.", value)
        return None
    available = torch.cuda.device_count()
    if isinstance(value, str) and value.strip().lower() == "auto":
        count = available
    else:
        count = int(value)
        if count < 1:
            raise ValueError("Generative.inference.num_gpus must be a positive integer or 'auto'.")
        if count > available:
            raise ValueError(f"Generative.inference.num_gpus={count} but only {available} CUDA devices are visible.")
    return [f"cuda:{i}" for i in range(count)] if count > 1 else None


# ---------------------------------------------------------------------------
# Worker side
# ---------------------------------------------------------------------------

class _Sampler:
    """Model, diffusion process and post-processing assets on one device."""

    def __init__(self, generative: Mapping[str, Any], device: torch.device):
        from common.diffusion_v2_sample import build_chirality_guidance, load_v2_sampling_assets
        from common.diffusion_v2_train import build_enhanced_model
        from utils.diffusion_v2 import EnhancedDiffusion, build_collective_smoother
        from utils.mdtraj_io import load_topology

        self.device = device
        self.enhanced_cfg = dict(generative.get("enhanced", {}) or {})
        checkpoint = str(generative["inference"]["checkpoint"])
        topology_path = generative["data"].get("topology_path") or generative["data"].get("psf_path")
        self.topology = load_topology(str(topology_path))
        self.num_atoms = int(self.topology.n_atoms)
        self.model = build_enhanced_model(generative["model"], self.enhanced_cfg, self.topology, device)
        self.model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        self.model.eval()
        diff_cfg = generative["diffusion"]
        self.diffusion = EnhancedDiffusion(
            timesteps=int(diff_cfg["timesteps"]),
            beta_schedule=str(diff_cfg.get("beta_schedule", "cosine")),
            device=device,
            prediction_type=str(self.enhanced_cfg.get("prediction_type", "v")),
            zero_terminal_snr=bool(self.enhanced_cfg.get("zero_terminal_snr", True)),
            min_snr_gamma=float(self.enhanced_cfg.get("min_snr_gamma", 5.0)),
        )
        self.assets = load_v2_sampling_assets(os.path.dirname(os.path.abspath(checkpoint)), device)
        self.smoother = build_collective_smoother(
            self.topology, sigma_res=float(self.enhanced_cfg.get("collective_sigma_res", 3.0)), device=device)
        self.guide = build_chirality_guidance(self.topology, self.assets, self.enhanced_cfg)

    def mixed_noise(self, requests, max_batch_size, seed):
        from common.diffusion_autonoise import generate_mixed_noise_v2
        return generate_mixed_noise_v2(self.model, self.diffusion, requests, self.num_atoms, self.device,
                                       self.assets, self.enhanced_cfg, self.smoother, max_batch_size, seed,
                                       x0_guidance=self.guide)

    def sample(self, num_samples, noise_scale, sample_batch, seed):
        """Same per-batch procedure as ``run_diffusion_inference_v2``; returns (final_nm, raw_nm|None)."""
        from common.diffusion_v2_sample import finalize_v2_batch, v2_sampler_settings
        torch.manual_seed(int(seed))
        np.random.seed(int(seed) % (2 ** 32))
        settings = v2_sampler_settings(self.enhanced_cfg)
        mode = settings["noise_schedule_mode"].strip().lower()
        smoother = self.smoother if (noise_scale > 1.0 and mode != "constant") else None
        do_refine = bool(self.enhanced_cfg.get("geometry_refinement", True))
        finals, raws, done = [], [], 0
        while done < num_samples:
            n = min(sample_batch, num_samples - done)
            x_norm = self.diffusion.sample_batch(self.model, n, self.num_atoms, noise_scale=float(noise_scale),
                                                 collective_smoother=smoother, x0_guidance=self.guide, **settings)
            final_nm, raw_nm = finalize_v2_batch(x_norm, self.assets, self.model.angle_pairs, self.enhanced_cfg)
            finals.append(final_nm.float().cpu().numpy())
            if do_refine:
                raws.append(raw_nm.float().cpu().numpy())
            done += n
            logger.info("[%s] sampled %d/%d", self.device, done, num_samples)
        final = np.concatenate(finals) if finals else np.empty((0, self.num_atoms, 3), np.float32)
        return final, (np.concatenate(raws) if raws else None)

    def guide_stats(self):
        if self.guide is None:
            return None
        return {k: list(v) for k, v in self.guide.stats.items()}


def _worker(rank: int, device: str, generative: Mapping[str, Any], tasks, results) -> None:
    try:
        dev = torch.device(device)
        torch.cuda.set_device(dev)
        sampler = _Sampler(generative, dev)
    except BaseException:  # noqa: BLE001 - report every start-up failure to the parent
        results.put((rank, "ready", False, traceback.format_exc()))
        return
    results.put((rank, "ready", True, None))
    while True:
        task = tasks.get()
        if task is None:
            return
        task_id, kind, args = task
        try:
            out = getattr(sampler, kind)(*args)
            results.put((rank, task_id, True, out))
        except BaseException:  # noqa: BLE001
            results.put((rank, task_id, False, traceback.format_exc()))


# ---------------------------------------------------------------------------
# Parent side
# ---------------------------------------------------------------------------

class V2SamplerPool:
    """One persistent sampling worker per GPU."""

    def __init__(self, generative: Mapping[str, Any], devices: Sequence[str]):
        import torch.multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.devices = list(devices)
        self._results = ctx.Queue()
        self._tasks = [ctx.Queue() for _ in self.devices]
        self._procs = []
        self._next_id = 0
        plain = _plain(generative)
        for rank, device in enumerate(self.devices):
            proc = ctx.Process(target=_worker, args=(rank, device, plain, self._tasks[rank], self._results),
                               daemon=True)
            proc.start()
            self._procs.append(proc)
        errors = []
        for _ in self.devices:
            rank, _, ok, err = self._get()
            if not ok:
                errors.append(f"worker {rank} ({self.devices[rank]}):\n{err}")
        if errors:
            self.close()
            raise RuntimeError("Sampling worker start-up failed:\n" + "\n".join(errors))
        logger.info("Multi-GPU sampling pool ready on %s", ", ".join(self.devices))

    def _get(self):
        import queue
        while True:
            try:
                return self._results.get(timeout=60)
            except queue.Empty:
                dead = [r for r, p in enumerate(self._procs) if not p.is_alive()]
                if dead:
                    raise RuntimeError(f"Sampling worker(s) {dead} died unexpectedly.")

    def _run(self, assignments: Dict[int, Tuple[str, tuple]]) -> Dict[int, Any]:
        """Send one task per rank and wait for all of them; returns rank -> output."""
        ids = {}
        for rank, (kind, args) in assignments.items():
            ids[self._next_id] = rank
            self._tasks[rank].put((self._next_id, kind, args))
            self._next_id += 1
        out, errors = {}, []
        while len(out) + len(errors) < len(ids):
            rank, task_id, ok, value = self._get()
            if task_id not in ids:
                continue
            if ok:
                out[rank] = value
            else:
                errors.append(f"worker {rank} ({self.devices[rank]}):\n{value}")
        if errors:
            raise RuntimeError("Multi-GPU sampling failed:\n" + "\n".join(errors))
        return out

    def mixed_noise(self, requests, max_batch_size: int, seed: int) -> np.ndarray:
        """Drop-in for ``generate_mixed_noise_v2`` over all workers (same chunk seeds)."""
        by_scale: Dict[float, List[Tuple[int, int]]] = {}
        for position, (scale, sample_id) in enumerate(requests):
            by_scale.setdefault(float(scale), []).append((int(sample_id), position))
        chunks = []
        for scale in sorted(by_scale):
            items = sorted(by_scale[scale])
            chunks += [(scale, items[i:i + max_batch_size]) for i in range(0, len(items), max_batch_size)]
        shares: Dict[int, List[Tuple[float, int, int]]] = {}
        for k, (scale, chunk) in enumerate(chunks):
            shares.setdefault(k % len(self.devices), []).extend((scale, i, p) for i, p in chunk)
        assignments = {rank: ("mixed_noise", ([(s, i) for s, i, _ in share], max_batch_size, seed))
                       for rank, share in shares.items()}
        out = self._run(assignments)
        first = next(iter(out.values()))
        merged = np.empty((len(requests),) + first.shape[1:], dtype=np.float32)
        for rank, share in shares.items():
            merged[[p for _, _, p in share]] = out[rank]
        return merged

    def sample(self, num_samples: int, noise_scale: float, sample_batch: int, seed: int):
        """``num_samples`` structures split over the workers; returns (final_nm, raw_nm|None)."""
        n = len(self.devices)
        counts = [num_samples // n + (1 if r < num_samples % n else 0) for r in range(n)]
        assignments = {r: ("sample", (c, float(noise_scale), int(sample_batch), int(seed) + r))
                       for r, c in enumerate(counts) if c > 0}
        out = self._run(assignments)
        ranks = sorted(out)
        final = np.concatenate([out[r][0] for r in ranks])
        raws = [out[r][1] for r in ranks]
        raw = None if any(x is None for x in raws) else np.concatenate(raws)
        return final, raw

    def chirality_summary(self) -> Optional[Dict[str, float]]:
        out = self._run({r: ("guide_stats", ()) for r in range(len(self.devices))})
        merged: Dict[float, list] = {}
        for stats in out.values():
            for k, v in (stats or {}).items():
                merged.setdefault(k, []).extend(v)
        if not merged:
            return None
        return {f"{k:g}": float(sum(v) / len(v)) for k, v in sorted(merged.items(), reverse=True)}

    def close(self) -> None:
        for q in self._tasks:
            try:
                q.put(None)
            except Exception:  # noqa: BLE001
                pass
        for p in self._procs:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
        self._procs = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _plain(obj):
    """Deep-convert mappings/sequences to plain dicts/lists so they pickle across spawn."""
    if isinstance(obj, Mapping):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj
