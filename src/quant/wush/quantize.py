"""WUSH floating W4A4 primitives adapted from Apache-2.0 vendor/WUSH."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class WUSHConfig:
    bits: int = 4
    activation_bits: int = 4
    samples: int = 32
    seed: int = 7
    format: str = "mxfp4"
    method: str = "gptq"
    damping: float = 0.01

    def __post_init__(self) -> None:
        if self.bits != 4 or self.activation_bits != 4:
            raise ValueError("WUSH supports floating W4A4 only")
        if self.format not in ("mxfp4", "nvfp4") or self.method not in ("gptq", "rtn"):
            raise ValueError("Unsupported WUSH format/method")
        if self.samples < 1 or not math.isfinite(self.damping) or self.damping <= 0:
            raise ValueError("Positive samples and damping required")

    @property
    def group_size(self) -> int:
        return 32 if self.format == "mxfp4" else 16


def fp4_qdq(
    value: Tensor, format: str = "mxfp4", existing_scale: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Vendor E2M1 ties-to-even with E8M0/E4M3 group scales; FP32 math."""
    if format not in ("mxfp4", "nvfp4"):
        raise ValueError("Unsupported FP4 format")
    group = 32 if format == "mxfp4" else 16
    if value.shape[-1] % group:
        raise ValueError("FP4 input width must be divisible by group size")
    original = value.dtype
    x = value.float().unflatten(-1, (-1, group))
    dt = torch.float8_e8m0fnu if format == "mxfp4" else torch.float8_e4m3fn
    ss, gs = (4.0, 1.0 / 3.0) if format == "mxfp4" else (6.0, 0.1)
    if existing_scale is None:
        scale = (
            (x.abs().amax(-1, keepdim=True) / (ss * gs))
            .clamp(torch.finfo(dt).min, torch.finfo(dt).max)
            .to(dt)
            .float()
        )
    else:
        scale = existing_scale
    divisor = scale * gs
    normalized = x / torch.where(divisor > 0, divisor, torch.ones_like(divisor))
    magnitude = normalized.abs()
    # E2M1 spacings .5 (0..2), 1 (2..4), 2 (4..6); round implements even-code ties.
    rounded = torch.where(
        magnitude <= 2,
        torch.round(magnitude * 2) * 0.5,
        torch.where(
            magnitude <= 4, torch.round(magnitude), torch.round(magnitude * 0.5) * 2
        ),
    ).clamp_max(6)
    y = torch.copysign(rounded, normalized) * divisor
    return y.flatten(-2).to(original), scale


def dampen(gram: Tensor, ratio: float) -> Tensor:
    result = gram.clone()
    diag = result.diagonal(dim1=-2, dim2=-1)
    diag.add_(ratio * diag.mean(-1, keepdim=True))
    # Entirely dead blocks have no data-aware direction: identity regularization.
    dead = diag.abs().amax(-1, keepdim=True) == 0
    diag.add_(dead.to(diag.dtype))
    return result


SPECTRAL_DIAGNOSTICS = []


def wush_transform(weight_gram: Tensor, activation_gram: Tensor) -> Tensor:
    """Closed-form balanced H diag(lambda^-1/4) U^T L^T."""
    original_dtype = weight_gram.dtype
    if original_dtype == torch.float32:
        l32 = torch.linalg.cholesky(weight_gram)
        eig32 = torch.linalg.eigvalsh(l32.T @ activation_gram @ l32)
        if (eig32 <= 0).any():
            SPECTRAL_DIAGNOSTICS.append(
                {
                    "fp32_eigen_min": float(eig32.min()),
                    "fp32_eigen_max": float(eig32.max()),
                    "tf32_allowed": torch.backends.cuda.matmul.allow_tf32,
                }
            )
    weight_gram, activation_gram = weight_gram.double(), activation_gram.double()
    size = weight_gram.shape[-1]
    h = torch.ones(1, 1, dtype=weight_gram.dtype, device=weight_gram.device)
    while h.shape[0] < size:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    h = h / math.sqrt(size)
    l = torch.linalg.cholesky(weight_gram)
    eigenvalues, u = torch.linalg.eigh(l.transpose(-2, -1) @ activation_gram @ l)
    if not torch.isfinite(eigenvalues).all() or (eigenvalues <= 0).any():
        raise ValueError("WUSH requires positive-definite dampened Gram matrices")
    return (
        (h * eigenvalues.pow(-0.25).unsqueeze(-2))
        @ u.transpose(-2, -1)
        @ l.transpose(-2, -1)
    ).to(original_dtype)


def apply_transform(value: Tensor, transform: Tensor) -> Tensor:
    shape = value.shape
    return torch.einsum(
        "gji,...gi->...gj",
        transform.float(),
        value.float().unflatten(-1, (-1, transform.shape[-1])),
    ).reshape(shape)


@torch.no_grad()
def quantize_weight(
    weight: Tensor, hessian: Tensor, config: WUSHConfig
) -> tuple[Tensor, Tensor]:
    """Vendor two-level GPTQ; FP32 transforms deliberately retain precision."""
    group = config.group_size
    if weight.shape[-1] % group:
        raise ValueError("WUSH does not silently pad nondivisible Linear widths")
    w, h = weight.float().clone(), hessian.float()
    hd = dampen(h, config.damping)
    inverse_factor = None
    if config.method == "gptq":
        inverse_factor = torch.linalg.cholesky(
            torch.cholesky_inverse(torch.linalg.cholesky(hd))
        )
    transforms, fake_blocks = [], []
    for start in range(0, w.shape[-1], group):
        stop = start + group
        block = w[:, start:stop].clone()
        effective = hd[start:stop, start:stop]
        if inverse_factor is not None:
            effective = torch.cholesky_inverse(inverse_factor[start:stop, start:stop])
        t = wush_transform(
            dampen(block.T @ block / block.shape[0], config.damping),
            dampen(h[start:stop, start:stop], config.damping),
        )
        transformed = torch.linalg.solve(t.T, block.T).T
        transformed_h = t @ effective @ t.T
        if config.method == "gptq":
            inner = torch.linalg.cholesky(
                torch.cholesky_inverse(torch.linalg.cholesky(transformed_h))
            )
            inner = inner / inner.diagonal().unsqueeze(0)
            _, scales = fp4_qdq(transformed, config.format)
            work = transformed.clone()
            for i in range(group):
                fake, _ = fp4_qdq(work, config.format, scales)
                error = fake[:, i : i + 1] - work[:, i : i + 1]
                work[:, i:] += error * inner[i:, i].unsqueeze(0)
        else:
            fake, _ = fp4_qdq(transformed, config.format)
        coefficient = fake @ t
        if inverse_factor is not None:
            factor = torch.linalg.solve_triangular(
                inverse_factor[start:stop, start:stop],
                inverse_factor[start:, start:stop],
                upper=False,
                left=False,
            )
            w[:, start:] += (coefficient - block) @ factor.T
        fake_blocks.append(fake)
        transforms.append(t)
    return torch.cat(fake_blocks, -1).to(weight.dtype), torch.stack(transforms).float()
