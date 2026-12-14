"""GPTAQ W4A16 with paired clean/quantized activation calibration."""

import math
from dataclasses import dataclass


@dataclass
class GPTAQConfig:
    bits: int = 4
    symmetric: bool = False
    group_size: int = 128
    samples: int = 32
    damping: float = 0.01
    block_size: int = 128
    act_order: bool = False
    seed: int = 7
    alpha: float = 0.25

    def __post_init__(self) -> None:
        if type(self.bits) is not int or self.bits != 4:
            raise ValueError("The integrated GPTAQ recipe supports W4A16 only")
        for name in ("samples", "block_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            type(self.group_size) is not int
            or self.group_size < -1
            or self.group_size == 0
        ):
            raise ValueError("group_size must be positive or -1")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if type(self.symmetric) is not bool or type(self.act_order) is not bool:
            raise ValueError("symmetric and act_order must be booleans")
        if not math.isfinite(self.damping) or not 0 < self.damping < 1:
            raise ValueError("damping must be finite and in (0, 1)")
        if not math.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")


__all__ = ["GPTAQConfig"]
