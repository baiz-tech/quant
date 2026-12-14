"""QTIP Trellis/LDLQ weight rounding with optional YAQA two-sided curvature."""

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from ._reference.bitshift import bitshift_codebook
from ._reference.math_utils import block_LDL


@dataclass
class QTIPConfig:
    bits: int = 2
    samples: int = 32
    seed: int = 7
    state_bits: int = 16
    vector_size: int = 2
    lut_bits: int = 9
    tile_rows: int = 16
    tile_cols: int = 16
    scale_override: float = 0.9
    damping: float = 0.01
    max_retries: int = 6
    fisher_target: str = "auto"
    fisher_probes: int = 1
    inactive_layer: str = "preserve"
    codebook: str = ""

    def __post_init__(self) -> None:
        if not 4 <= self.state_bits <= 16 or not 1 <= self.lut_bits <= 15:
            raise ValueError("Invalid Trellis state or LUT bit budget")
        if self.bits != 2:
            raise ValueError("The validated initial QTIP/YAQA recipe supports W2")
        if self.samples < 1 or self.fisher_probes < 1 or self.max_retries < 1:
            raise ValueError("Calibration and retry budgets must be positive")
        if not math.isfinite(self.damping) or self.damping <= 0:
            raise ValueError("damping must be finite and positive")
        if not math.isfinite(self.scale_override) or self.scale_override <= 0:
            raise ValueError("scale_override must be finite and positive")
        if self.inactive_layer not in {"error", "preserve", "qtip", "encoder"}:
            raise ValueError("Unknown inactive-layer policy")
        if self.fisher_target not in {"auto", "classification_ce", "action", "encoder"}:
            raise ValueError("Unknown Fisher target")
        if (self.tile_rows, self.tile_cols, self.vector_size) != (16, 16, 2):
            raise ValueError("Initial recipe requires 16x16 tiles and V=2")


def load_codebook(
    config: QTIPConfig, device: torch.device
) -> tuple[bitshift_codebook, str]:
    path = Path(config.codebook)
    if not path.is_file():
        raise FileNotFoundError("Pass the explicit reference codebook path")
    lut = torch.load(path, map_location=device, weights_only=True)
    if (
        lut.shape != (2**config.lut_bits, config.vector_size)
        or not torch.isfinite(lut).all()
    ):
        raise ValueError("Invalid QTIP codebook")
    cb = (
        bitshift_codebook(
            config.state_bits,
            config.bits,
            config.vector_size,
            config.lut_bits,
            "quantlut_sym",
            tlut=lut,
        )
        .to(device)
        .float()
    )
    return cb, hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_curvature(matrix: Tensor, width: int) -> Tensor:
    if matrix.shape != (width, width) or not matrix.is_floating_point():
        raise ValueError("Curvature shape/type mismatch")
    if not torch.isfinite(matrix).all():
        raise ValueError("Nonfinite curvature")
    if matrix.diag().mean() <= 0:
        raise ValueError(
            "No positive curvature; check calibration gradient connectivity"
        )
    return (matrix.double() + matrix.double().T) / 2


def _factor(matrix: Tensor, tile: int, config: QTIPConfig) -> tuple[Tensor, Tensor]:
    # The jepa retries are unbounded; cap retries and fail clearly instead.
    original = matrix.clone()
    for attempt in range(config.max_retries):
        trial = original.clone()
        trial.diagonal().add_(config.damping * 10**attempt)
        result = block_LDL(trial, tile)
        if result is not None:
            lower = result[0].float()
            lower.diagonal().zero_()
            return lower, trial.float()
    raise ValueError("Block LDL failed after bounded damping retries")
