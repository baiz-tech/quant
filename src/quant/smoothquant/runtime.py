"""Serializable input smoothing and dynamic INT8 activation Q/DQ hooks."""

from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import Linear, Module

from quant.activation_quantization import linear_modules

from .quantize import SmoothQuantConfig

SCALE_BUFFER = "_smoothquant_scale"


def state_key(path: str, suffix: str) -> str:
    return f"{path}.{suffix}" if path else suffix


def descriptor(paths: Sequence[str], config: SmoothQuantConfig) -> dict:
    return {
        "method": "smoothquant",
        "version": 1,
        "linear_paths": sorted(paths),
        "scales": {name: state_key(name, SCALE_BUFFER) for name in sorted(paths)},
        "weight_format": "symmetric_int8_per_output_channel",
        "activation_format": "symmetric_int8_dynamic_per_token",
        "arithmetic_dtype": "float32",
        "linear_compute_dtype": "original",
        "smooth_only": config.smooth_only,
    }


def _validate_descriptor(
    encoder: Module, metadata: dict[str, object]
) -> tuple[object, dict[str, Linear], list[str]]:
    config = SmoothQuantConfig(**metadata["config"])
    runtime = metadata["activation_quantization"]
    paths = runtime.get("linear_paths")
    if (
        not isinstance(paths, list)
        or not paths
        or any(not isinstance(p, str) for p in paths)
    ):
        raise ValueError("Invalid SmoothQuant Linear path inventory")
    if sorted(set(paths)) != paths or runtime != descriptor(paths, config):
        raise ValueError("Invalid SmoothQuant activation descriptor")
    linears = linear_modules(encoder)
    inactive = metadata.get("inactive_linears", [])
    if not isinstance(inactive, list) or any(not isinstance(p, str) for p in inactive):
        raise ValueError("Invalid inactive Linear inventory")
    if (
        sorted(set(inactive)) != inactive
        or set(paths) & set(inactive)
        or set(paths) | set(inactive) != set(linears)
    ):
        raise ValueError("SmoothQuant target inventory differs from original encoder")
    if sorted(metadata["changed_weights"]) != sorted(
        state_key(p, "weight") for p in paths
    ):
        raise ValueError(
            "SmoothQuant changed-weight scope differs from runtime targets"
        )
    return config, linears, paths


def validate_runtime(
    encoder: Module, metadata: dict[str, object], state: dict[str, Tensor]
) -> set[str]:
    """Validate the exact declared buffer scope without mutating the encoder."""
    _, linears, paths = _validate_descriptor(encoder, metadata)
    keys = set()
    for path in paths:
        key = state_key(path, SCALE_BUFFER)
        if key not in state:
            raise ValueError(f"Missing smoothing scale: {key}")
        scale = state[key]
        if (
            not isinstance(scale, torch.Tensor)
            or scale.dtype != torch.float32
            or scale.shape != (linears[path].in_features,)
        ):
            raise ValueError(f"Invalid smoothing scale shape/dtype: {key}")
        if not (torch.isfinite(scale).all() and (scale > 0).all()):
            raise ValueError(f"Smoothing scale must be finite and positive: {key}")
        keys.add(key)
    declared = {k for k in state if k.rsplit(".", 1)[-1] == SCALE_BUFFER}
    if declared != keys:
        raise ValueError("Unexpected SmoothQuant scale buffers")
    return keys
