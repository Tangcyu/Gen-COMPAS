"""Lazy step dispatcher and internal isolated-stage command."""

from __future__ import annotations

import argparse
from typing import Any, Mapping


STEP_NAMES = (
    "train_diffusion",
    "autonoise_diffusion",
    "sample_diffusion",
    "train_committor",
    "committor_slice",
    "clustering",
    "occupancy",
    "namd",
    "openmm",
    "riteweight",
    "fel_estimate",
)


def run_step(step: str, config: Mapping[str, Any]):
    """Run one configured Gen-COMPAS step and return its outputs."""
    if step == "train_diffusion":
        from common.config import generative_variant_banner, generative_variant_name
        variant = generative_variant_name(config)
        print(f"[train_diffusion] {generative_variant_banner(config)}", flush=True)
        if config["Generative"]["training"].get("distributed", {}).get("enabled", False):
            # The launcher selects the original or enhanced trainer module.
            from tools.diffusion_torchrun import run_distributed_training
            return run_distributed_training(config)
        if variant == "enhanced":
            from common.diffusion_v2_train import train_diffusion_model_v2
            return train_diffusion_model_v2(config["Generative"])
        from common.diffusion_train import train_diffusion_model
        return train_diffusion_model(config["Generative"])
    if step == "autonoise_diffusion":
        if not config["Generative"].get("autonoise", {}).get("enabled", False):
            raise ValueError("autonoise_diffusion requires Generative.autonoise.enabled: true.")
        from common.autonoise_state import accept_autonoise_result, calibration_fingerprint
        from common.diffusion_autonoise import run_autonoise
        fingerprint = calibration_fingerprint(config)
        report = run_autonoise(config)
        selection = accept_autonoise_result(config, report, fingerprint)
        print(f"AutoNoise selected noise_scale={selection['noise_scale']}; outputs: {selection['output_dir']}")
        return report
    if step == "sample_diffusion":
        if config["Generative"].get("autonoise", {}).get("enabled", False):
            from common.autonoise_state import apply_autonoise_selection
            apply_autonoise_selection(config)
        from common.config import generative_variant_banner, generative_variant_name
        print(f"[sample_diffusion] {generative_variant_banner(config)}", flush=True)
        if generative_variant_name(config) == "enhanced":
            from common.diffusion_v2_sample import run_diffusion_inference_v2
            return run_diffusion_inference_v2(config["Generative"])
        from common.diffusion_sample import run_diffusion_inference
        return run_diffusion_inference(config["Generative"])
    if step == "train_committor":
        from common.vcn_train import train_committor_model
        return train_committor_model(config["VCN"], config["RiteWeight"])
    if step == "committor_slice":
        from common.vcn_slice import run_committor_slice
        return run_committor_slice(config["VCN"], config["RiteWeight"])
    if step == "clustering":
        from tools.clustering import run_clustering
        return run_clustering(config["Clustering"])
    if step == "occupancy":
        from tools.occupancy import add_occupancy
        return add_occupancy(config["Occupancy"])
    if step == "namd":
        from tools.namd import run_namd_workflow
        return run_namd_workflow(config["NAMD"])
    if step == "openmm":
        from tools.openmm_md import run_openmm_workflow
        return run_openmm_workflow(config["OpenMM"])
    if step == "riteweight":
        from tools.riteweight import run_riteweight
        return run_riteweight(config["RiteWeight"])
    if step == "fel_estimate":
        from tools.felestimate import run_fel_estimate
        return run_fel_estimate(config["FEL_estimate"])
    raise ValueError(f"Unknown step {step!r}; choose from {', '.join(STEP_NAMES)}.")


def main(argv=None):
    """Run one stage from an already resolved effective configuration."""
    parser = argparse.ArgumentParser(
        description="Internal isolated-stage runner for the Gen-COMPAS workflow."
    )
    parser.add_argument("--step", required=True, choices=STEP_NAMES)
    parser.add_argument("--config", required=True, help="Resolved YAML configuration")
    args = parser.parse_args(argv)

    from common.config import load_config, write_effective_config

    config = load_config(args.config)
    result = run_step(args.step, config)
    if args.step == "autonoise_diffusion":
        write_effective_config(config, args.config)
    return result


if __name__ == "__main__":
    main()
