"""Strictly scoped serializable WUSH FP32 input transforms and FP4 QDQ."""

from collections.abc import Sequence
from dataclasses import asdict

import torch
from torch import Tensor
from torch.nn import Linear, Module

from quant.activation_quantization import linear_modules

from .quantize import WUSHConfig

TRANSFORM_BUFFER = "_wush_transform"


def state_key(path: str, suffix: str) -> str:
    return f"{path}.{suffix}" if path else suffix


def descriptor(paths: Sequence[str], config: WUSHConfig) -> dict:
    return {
        "method": "wush",
        "version": 1,
        "linear_paths": sorted(paths),
        "transforms": {p: state_key(p, TRANSFORM_BUFFER) for p in sorted(paths)},
        "format": config.format,
        "group_size": config.group_size,
        "arithmetic_dtype": "float32",
        "linear_compute_dtype": "original",
        "weight_bits": 4,
        "activation_bits": 4,
    }


def _validate_descriptor(
    encoder: Module, metadata: dict[str, object]
) -> tuple[object, dict[str, Linear], list[str]]:
    try:
        config = WUSHConfig(**metadata["config"])
    except (TypeError, KeyError) as error:
        raise ValueError("Invalid WUSH configuration") from error
    if asdict(config) != metadata["config"] or metadata.get("method", "wush") != "wush":
        raise ValueError("Incomplete WUSH configuration or wrong method")
    runtime = metadata["activation_quantization"]
    paths = runtime.get("linear_paths")
    if (
        not isinstance(paths, list)
        or not paths
        or any(not isinstance(p, str) for p in paths)
        or paths != sorted(set(paths))
        or runtime != descriptor(paths, config)
    ):
        raise ValueError("Invalid WUSH activation descriptor")
    linears = linear_modules(encoder)
    inactive = metadata.get("inactive_linears", [])
    if (
        not isinstance(inactive, list)
        or any(not isinstance(p, str) for p in inactive)
        or inactive != sorted(set(inactive))
        or set(paths) & set(inactive)
        or set(paths) | set(inactive) != set(linears)
    ):
        raise ValueError("Invalid WUSH Linear scope")
    if sorted(metadata["changed_weights"]) != sorted(
        state_key(p, "weight") for p in paths
    ):
        raise ValueError("Invalid WUSH changed-weight scope")
    return config, linears, paths


def validate_runtime(
    encoder: Module, metadata: dict[str, object], state: dict[str, Tensor]
) -> set[str]:
    config, linears, paths = _validate_descriptor(encoder, metadata)
    keys = set()
    for path in paths:
        module = linears[path]
        key = state_key(path, TRANSFORM_BUFFER)
        value = state.get(key)
        if (
            module.in_features % config.group_size
            or not isinstance(value, torch.Tensor)
            or value.dtype != torch.float32
            or value.shape
            != (
                module.in_features // config.group_size,
                config.group_size,
                config.group_size,
            )
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"Invalid WUSH transform: {key}")
        singular = torch.linalg.svdvals(value)
        if (
            (singular[:, -1] <= 0).any()
            or not torch.isfinite(singular).all()
            or (singular[:, 0] / singular[:, -1] > 1e8).any()
        ):
            raise ValueError(f"Singular/ill-conditioned WUSH transform: {key}")
        keys.add(key)
    if {k for k in state if k.rsplit(".", 1)[-1] == TRANSFORM_BUFFER} != keys:
        raise ValueError("Unexpected WUSH transform buffers")
    return keys
