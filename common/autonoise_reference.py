"""Named AutoNoise reference trajectories, with optional zero-based frame slices."""
from collections.abc import Mapping


def reference_states(reference):
    """Accept any number of named states; retain the legacy state_a/state_b form."""
    states = reference.get("states")
    if states is None:
        states = {"A": reference.get("state_a"), "B": reference.get("state_b")}
    if not isinstance(states, Mapping) or len(states) < 2:
        raise ValueError("autonoise.reference.states needs at least two named states.")
    normalized = {}
    for name, value in states.items():
        if not isinstance(name, str) or not name or name in {"intermediate", "outlier", "invalid"} or "|" in name:
            raise ValueError(f"Invalid AutoNoise reference state name: {name!r}")
        spec = {"dcd_path": value} if isinstance(value, str) else dict(value or {})
        if not isinstance(spec.get("dcd_path"), str) or not spec["dcd_path"]:
            raise ValueError(f"Reference state {name} needs a DCD path.")
        unknown = set(spec) - {"dcd_path", "start", "stop", "stride"}
        if unknown:
            raise ValueError(f"Unknown reference options for {name}: {sorted(unknown)}")
        spec.setdefault("start", 0)
        spec.setdefault("stop", None)
        spec.setdefault("stride", 1)
        for key in ("start", "stride"):
            v = spec[key]
            if isinstance(v, bool) or not isinstance(v, int) or v < (key == "stride"):
                raise ValueError(f"Invalid reference {name}.{key}: {v}")
        stop = spec["stop"]
        if stop is not None and (isinstance(stop, bool) or not isinstance(stop, int) or stop <= spec["start"]):
            raise ValueError(f"Invalid exclusive stop for reference {name}: {stop}")
        normalized[name] = spec
    return normalized
