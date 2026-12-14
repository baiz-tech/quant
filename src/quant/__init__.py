"""Standalone encoder compression and inference."""

from collections.abc import Callable, Iterable
from pathlib import Path

import torch
from loguru import logger

from . import models
from .artifact import FORMATS, CalibrationState
from .naive.runtime import fingerprint

__all__ = ["CalibrationState", "calibrate", "load_encoder", "pack", "quantize"]
OPTIONS = {
    "smoothquant": {"alpha", "min_scale"},
    "gptaq": {"alpha", "damping", "block_size"},
    "wush": {"damping"},
    "qtip-yaqa": {"damping", "fisher_probes"},
    "wush-qtip": set(),
}


def calibrate(
    *,
    encoder: str,
    checkpoint: str | Path,
    method: str,
    samples: Iterable[dict[str, torch.Tensor]],
    max_samples: int = 32,
    seed: int = 7,
    device: str = "cuda:0",
    config: dict | None = None,
    objective: Callable | None = None,
) -> CalibrationState:
    from .calibrated.tasks import requested_full_precision
    from .calibration import collect, solve

    if (
        encoder not in models.SIGNATURES
        or method not in FORMATS
        or max_samples < 1
        or seed < 0
    ):
        raise ValueError("Invalid encoder, method, sample limit or seed")
    if objective is not None and method != "qtip-yaqa":
        raise ValueError("Custom objective requires qtip-yaqa")
    config = {"version": 1} if config is None else config
    options = config.get("options", {})
    if (
        config.get("version") != 1
        or set(config) - {"version", "options"}
        or not isinstance(options, dict)
        or set(options) - OPTIONS[method]
    ):
        raise ValueError("Invalid configuration version or method options")
    data = collect(encoder, samples, max_samples)
    model = models.source(encoder, checkpoint)
    source_hash = fingerprint(model.state_dict())
    target = "base-" + encoder.split("-")[0]
    logger.info(
        "Calibrating {} with {} on {} batches", encoder, method, len(data.calls)
    )
    with requested_full_precision():
        detail, tensors, names = solve(
            model.to(device), target, method, data, seed, options, objective
        )
    if not names:
        raise ValueError("Empty quantization scope")
    meta = {
        "version": 1,
        "encoder": encoder,
        "method": method,
        "layout": FORMATS[method],
        "input_signature": list(models.SIGNATURES[encoder]),
        "source_sha256": source_hash,
        "calibration_sha256": data.digest,
        "seed": seed,
        "batches": len(data.calls),
        "options": options,
        "objective": getattr(
            objective,
            "__qualname__",
            "encoder-probe" if method == "qtip-yaqa" else None,
        ),
        "layers": names,
        "original_precision": "float32",
        "backends": ["reference", "cuda-sm120"],
        "detail": detail,
    }
    return CalibrationState(
        meta, {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    )


def pack(
    state: CalibrationState, *, checkpoint: str | Path, output: str | Path
) -> Path:
    meta = state.manifest
    source = models.source(meta["encoder"], checkpoint).state_dict()
    if fingerprint(source) != meta["source_sha256"]:
        raise ValueError("Checkpoint fingerprint mismatch")
    removed = {name + ".weight" for name in meta["layers"]}
    if not removed <= source.keys():
        raise ValueError("Invalid layer scope")
    remaining = {"native." + k: v for k, v in source.items() if k not in removed}
    sizes = {
        "source_bytes": sum(v.nbytes for v in source.values()),
        "linear_bytes": sum(source[k].nbytes for k in removed),
        "packed_bytes": sum(t.nbytes for t in state.tensors.values()),
    }
    CalibrationState(meta | sizes, remaining | state.tensors)._write(output, "pack")
    logger.info("Published {}", output)
    return Path(output)


def quantize(
    *,
    encoder: str,
    checkpoint: str | Path,
    method: str,
    samples: Iterable[dict[str, torch.Tensor]],
    max_samples: int = 32,
    seed: int = 7,
    device: str = "cuda:0",
    config: dict | None = None,
    objective: Callable | None = None,
    output: str | Path,
) -> Path:
    if Path(output).exists():
        raise FileExistsError(output)
    return pack(
        calibrate(
            encoder=encoder,
            checkpoint=checkpoint,
            method=method,
            samples=samples,
            max_samples=max_samples,
            seed=seed,
            device=device,
            config=config,
            objective=objective,
        ),
        checkpoint=checkpoint,
        output=output,
    )


def load_encoder(
    path: str | Path, device: str = "cuda:0", backend: str = "auto"
) -> torch.nn.Module:
    if backend not in {"auto", "cuda", "reference"}:
        raise ValueError("Expected auto, cuda or reference backend")
    cuda = torch.device(device).type == "cuda"
    if backend == "cuda" and not cuda:
        raise ValueError("CUDA backend requires CUDA device")
    if (
        cuda
        and backend != "reference"
        and torch.cuda.get_device_capability(device) != (12, 0)
    ):
        raise ValueError("CUDA kernels require SM120. Select reference explicitly.")
    state = CalibrationState._read(path, "pack")
    meta = state.manifest
    model = models.build(meta["encoder"])
    native = {k[7:]: v for k, v in state.tensors.items() if k.startswith("native.")}
    missing, extra = model.load_state_dict(native, strict=False)
    if extra or set(missing) != {name + ".weight" for name in meta["layers"]}:
        raise ValueError("Incomplete native weights")
    packed = {k: v for k, v in state.tensors.items() if not k.startswith("native.")}
    from .runtime import install

    install(model.to(device), meta, packed, cuda and backend != "reference")
    return model.eval()
