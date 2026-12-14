"""SmoothQuant INT8 Q/DQ and calibrated channel reparameterization."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class SmoothQuantConfig:
    bits: int = 8
    samples: int = 32
    seed: int = 7
    alpha: float = 0.5
    smooth_only: bool = False
    scale_stat: str = "absmax"
    smoothing_scope: str = "all_linears"
    min_scale: float = 0.0
    zero_channel_policy: str = "identity"

    def __post_init__(self) -> None:
        if not isinstance(self.bits, int) or self.bits != 8:
            raise ValueError("SmoothQuant supports W8A8 only")
        if (
            isinstance(self.samples, bool)
            or not isinstance(self.samples, int)
            or self.samples < 1
        ):
            raise ValueError("samples must be a positive integer")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer")
        if not math.isfinite(self.alpha) or not 0 <= self.alpha <= 1:
            raise ValueError("alpha must be finite and in [0, 1]")
        if not isinstance(self.smooth_only, bool):
            raise TypeError("smooth_only must be boolean")

        if self.scale_stat not in {"absmax", "range"}:
            raise ValueError("scale_stat must be absmax or range")
        if self.smoothing_scope not in {"all_linears", "norm_inputs"}:
            raise ValueError("smoothing_scope must be all_linears or norm_inputs")
        if not math.isfinite(self.min_scale) or self.min_scale < 0:
            raise ValueError("min_scale must be finite and nonnegative")
        if self.zero_channel_policy not in {"identity", "clamp", "vendor"}:
            raise ValueError("Unknown zero_channel_policy")
        if self.zero_channel_policy != "identity" and self.min_scale <= 0:
            raise ValueError("clamp/vendor zero policy requires positive min_scale")


def int8_qdq(values: Tensor) -> Tensor:
    """Symmetric per-row INT8 fake quantization, preserving input dtype.

    Quantization arithmetic is FP32; no output, bias or accumulation quantization.
    Zero/underflowed row scales use one, matching the supplemental reference.
    """
    if not values.is_floating_point() or values.ndim < 1 or values.shape[-1] < 1:
        raise ValueError("Expected a floating tensor with nonempty feature dimension")
    work = values.float()
    scale = work.abs().amax(dim=-1, keepdim=True) / 127
    scale = torch.where(scale == 0, 1.0, scale)
    return ((work / scale).round().clamp(-127, 127) * scale).to(values.dtype)


def smoothing_scale(
    activation_absmax: Tensor,
    weight_absmax: Tensor,
    alpha: float = 0.5,
    *,
    min_scale: float = 0.0,
    zero_channel_policy: str = "identity",
) -> Tensor:
    """Compute channel balancing with explicitly selected zero/floor semantics."""
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be finite and in [0, 1]")
    if not math.isfinite(min_scale) or min_scale < 0:
        raise ValueError("min_scale must be finite and nonnegative")
    if zero_channel_policy not in {"identity", "clamp", "vendor"}:
        raise ValueError("Unknown zero_channel_policy")
    if zero_channel_policy != "identity" and min_scale <= 0:
        raise ValueError("clamp/vendor zero policy requires positive min_scale")
    if activation_absmax.ndim != 1 or activation_absmax.shape != weight_absmax.shape:
        raise ValueError("Expected matching channel vectors")
    a, w = activation_absmax.float(), weight_absmax.float()
    if not (
        torch.isfinite(a).all()
        and torch.isfinite(w).all()
        and (a >= 0).all()
        and (w >= 0).all()
    ):
        raise ValueError("Statistics must be finite and nonnegative")
    if zero_channel_policy == "identity":
        active = (a > 0) & (w > 0)
        a = torch.where(active, a, 1.0)
        w = torch.where(active, w, 1.0)
        if min_scale > 0:
            w = w.clamp(min=min_scale)
        scale = a.pow(alpha) / w.pow(1 - alpha)
        scale = torch.where(active, scale, 1.0)
    elif zero_channel_policy == "clamp":
        scale = a.pow(alpha) / w.clamp(min=min_scale).pow(1 - alpha)
    else:
        safe_w = torch.where(w > 0, w, 1.0)
        scale = a.pow(alpha) / safe_w.pow(1 - alpha)
        scale = torch.where(w > 0, scale, a)
    if min_scale > 0:
        scale = scale.clamp(min=min_scale)
    if not (torch.isfinite(scale).all() and (scale > 0).all()):
        raise ValueError("Smoothing scale must be finite and positive")
    return scale
