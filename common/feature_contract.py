"""Checks that RiteWeight and VCN use one identical feature representation."""

from __future__ import annotations

from typing import Any, Mapping, Optional

from vcn.zmatrix import FEATURE_SCHEMAS, zmatrix_scheme_name


def feature_schema(scheme=None) -> str:
    """Feature-schema tag for a Z-matrix scheme (default: sequential, sin/cos dihedrals)."""
    return FEATURE_SCHEMAS[zmatrix_scheme_name(scheme)]


FEATURE_SCHEMA = feature_schema()


def zmatrix_banner(scheme=None) -> str:
    name = zmatrix_scheme_name(scheme)
    if name == "sequential":
        return ("Internal coordinates: sequential chain Z-matrix, dihedrals as sin/cos "
                f"(no +-pi wrap, no fixed-anchor singularity) [{feature_schema(name)}]")
    return ("Internal coordinates: LEGACY fixed-anchor Z-matrix with raw dihedrals "
            f"(+-pi wraps and anchor-collinearity flips) [{feature_schema(name)}]")


def resolve_vcn_features(riteweight_config: Mapping[str, Any]) -> Optional[dict]:
    """Return the dedicated VCN featurization, or None when VCN shares RiteWeight.features.

    ``RiteWeight.outputs.vcn.vcn_features`` is ``false`` (default) or a mapping laid
    out like ``RiteWeight.features`` (``mode`` and ``internal_zmat``).
    """
    raw = riteweight_config.get("outputs", {}).get("vcn", {}).get("vcn_features", False)
    if raw is None or raw is False:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(
            "RiteWeight.outputs.vcn.vcn_features must be false or a mapping with "
            "'mode' and 'internal_zmat'."
        )
    if not raw.get("enabled", True):
        return None
    mode = raw.get("mode", "internal_zmat")
    if mode != "internal_zmat":
        raise ValueError(
            f"RiteWeight.outputs.vcn.vcn_features.mode must be internal_zmat, got {mode!r}."
        )
    return {"mode": mode, "internal_zmat": dict(raw.get("internal_zmat") or {})}


def validate_riteweight_vcn_featurization(
    vcn_config: Mapping[str, Any],
    riteweight_config: Mapping[str, Any],
) -> None:
    """Reject configurations that would train and evaluate VCN differently."""
    dedicated = resolve_vcn_features(riteweight_config)
    section = "RiteWeight.features" if dedicated is None else "RiteWeight.outputs.vcn.vcn_features"
    features = dedicated or riteweight_config.get("features", riteweight_config)
    mode = features.get("mode")
    internal = features.get("internal_zmat", {})

    problems = []
    if mode not in ("internal_zmat", "internal_zmat_cached"):
        problems.append(
            "RiteWeight features.mode must be internal_zmat or internal_zmat_cached "
            "(or set RiteWeight.outputs.vcn.vcn_features to featurize VCN separately)"
        )
    if not vcn_config.get("z_matrix", False):
        problems.append("VCN.z_matrix must be true")
    if vcn_config.get("use_all", False):
        problems.append("VCN.use_all must be false")
    if vcn_config.get("pair_distance", False):
        problems.append("VCN.pair_distance must be false")
    if vcn_config.get("periodic", False):
        problems.append(
            "VCN.periodic must be false to preserve RiteWeight's raw feature values"
        )

    rw_selection = internal.get("atomselect")
    vcn_selection = vcn_config.get("atomselect")
    if not rw_selection or rw_selection != vcn_selection:
        problems.append(
            f"{section}.internal_zmat.atomselect must exactly match "
            "VCN.atomselect"
        )
    if internal.get("atom_order") is not None:
        problems.append(
            f"{section}.internal_zmat.atom_order must be null when VCN uses atomselect"
        )
    if internal.get("max_atoms") is not None:
        problems.append(
            f"{section}.internal_zmat.max_atoms must be null for VCN consistency"
        )
    rw_scheme = zmatrix_scheme_name(internal.get("scheme"))
    vcn_scheme = zmatrix_scheme_name(vcn_config.get("zmatrix_scheme"))
    if rw_scheme != vcn_scheme:
        problems.append(
            f"{section}.internal_zmat.scheme ({rw_scheme}) must match "
            f"VCN.zmatrix_scheme ({vcn_scheme})"
        )
    if internal.get("order", "index") != "index":
        problems.append("RiteWeight internal atom order must be index")

    if problems:
        details = "\n  - ".join(problems)
        raise ValueError(
            "RiteWeight/VCN featurization mismatch:\n  - " + details
        )
