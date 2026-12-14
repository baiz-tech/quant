"""Normalized Sylvester/Paley Hadamard transforms for the encoder widths."""

import torch
from torch import Tensor


def supported_width(width: int) -> bool:
    return width > 0 and (
        (width & (width - 1)) == 0
        or (width % 12 == 0 and ((width // 12) & (width // 12 - 1)) == 0)
    )


def hadamard(value: Tensor, transpose: bool = False) -> Tensor:
    width = value.shape[-1]
    if not supported_width(width):
        raise ValueError(
            "Hadamard requires power-of-two or 12-times-power-of-two width; split fused QKV"
        )
    if width & (width - 1):
        # Paley order 12, as used in the prior LaWAM adaptation. This matrix
        # is not symmetric: preserve distinct forward and inverse transforms.
        residues = {i * i % 11 for i in range(1, 11)}
        matrix = torch.ones(12, 12, device=value.device, dtype=value.dtype)
        for i in range(11):
            for j in range(11):
                matrix[i + 1, j + 1] = 1 if (j - i) % 11 in residues else -1
        if transpose:
            matrix = matrix.T
        blocks = hadamard(value.reshape(-1, 12, width // 12))
        return (matrix @ blocks).reshape_as(value) / (12**0.5)
    result = value.clone()
    stride = 1
    while stride < width:
        pairs = result.reshape(*result.shape[:-1], -1, 2, stride)
        left, right = pairs.unbind(-2)
        result = torch.stack((left + right, left - right), dim=-2).reshape_as(result)
        stride *= 2
    return result / (width**0.5)
