"""Base-encoder WUSH A4 calibration and QTIP W2 packing."""

from pathlib import Path

import torch
from torch import Tensor
from torch.nn import Module

from quant.activation_quantization import linear_modules
from quant.calibrated.tasks import requested_full_precision
from quant.calibration import Inputs
from quant.naive.runtime import fingerprint
from quant.packed_encoder.artifact import (
    encode_payload,
)
from quant.qtip import QTIPConfig
from quant.qtip.pipeline import quantize
from quant.qtip.quantize import load_codebook
from quant.wush_qtip import stage1


@torch.no_grad()
def export(
    encoder: Module,
    target: str,
    calibration_directory: Inputs,
    samples: int = 32,
    seed: int = 7,
) -> tuple[dict, dict[str, Tensor]]:
    source = fingerprint(encoder.state_dict())
    config = QTIPConfig(
        samples=samples,
        seed=seed,
        codebook=str(Path(__file__).resolve().parents[1] / "assets/jepa-w2.pt"),
    )
    layers = {}
    with requested_full_precision():
        activation = stage1.prepare_stage1(
            encoder, {"samples": samples, "seed": seed}, calibration_directory, target
        )
        weight = quantize(
            encoder, "qtip", config, calibration_directory, target, packed_layers=layers
        )
        codebook, digest = load_codebook(config, next(encoder.parameters()).device)
    weight["config"]["codebook"] = "jepa-w2.pt"
    paths = activation["linear_paths"]
    if set(paths) != set(layers) or digest != weight["codebook_sha256"]:
        raise ValueError("Packed layer or codebook mismatch")
    linears = linear_modules(encoder)
    transforms = {
        stage1.key(path): getattr(linears[path], stage1.BUFFER) for path in paths
    }
    stage1.validate_stage1_runtime(encoder, activation, transforms)
    descriptor, state = encode_payload(
        {"layers": layers, "lut": codebook.tlut, "transforms": transforms}
    )
    metadata = {
        "method": "wush_qtip",
        "target": target,
        "source_encoder_sha256": source,
        "activation_stage": activation,
        "weight_stage": weight,
        "payload": descriptor,
        "kernel": "qutlass-mxfp4+qtip-trellis-cublas",
    }
    return metadata, state
