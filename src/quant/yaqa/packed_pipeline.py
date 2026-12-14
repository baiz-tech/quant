"""Export packed QTIP+YAQA encoder Linear weights."""

from dataclasses import asdict

import torch
from loguru import logger
from torch.nn import Module

from quant.calibrated.blocks import block_list, layout
from quant.calibrated.pipeline import load_calibration
from quant.calibration import Inputs, Objective
from quant.qtip.pipeline import collect_fisher
from quant.qtip.quantize import QTIPConfig, load_codebook
from quant.yaqa.fisher import split_linear

from .packed_round import _round_weight


def quantize(
    encoder: Module,
    config: QTIPConfig,
    directory: Inputs,
    target: str,
    objective: Objective | None,
    payload: dict[str, object],
) -> dict:
    calls, manifest_hash = load_calibration(directory, target, config.samples)
    prefix, blocks = block_list(encoder)
    device = next(encoder.parameters()).device
    codebook, codebook_hash = load_codebook(config, device)
    payload["lut"] = codebook.tlut.detach().cpu()
    factors, selected = collect_fisher(encoder, calls, target, config, objective)
    inactive = list(factors.inactive)
    changed, metrics = [], []
    del calls
    with torch.no_grad():
        for index, block in enumerate(blocks):
            spec = layout(block)
            names = [name for group in spec.gptq_groups for name in group]
            for linear_index, name in enumerate(names):
                layer = block.get_submodule(name)
                key = f"{prefix}.{index}.{name}"
                pairs = factors.pop(key)
                if key in inactive and config.inactive_layer == "preserve":
                    metrics.append({"weight": key + ".weight", "preserved": True})
                    continue
                count = split_linear(name, layer)
                packed, errors = [], []
                for part_index, (weight, (hin, hout)) in enumerate(
                    zip(layer.weight.detach().chunk(count, dim=0), pairs, strict=True)
                ):
                    seed = config.seed + index * 100 + linear_index * 3 + part_index
                    _, error = _round_weight(
                        weight,
                        hin,
                        codebook,
                        config,
                        hout=hout,
                        seed=seed,
                        packed=packed,
                    )
                    if len(packed) == part_index:
                        packed.append(None)
                    errors.append(error)
                payload["layers"][key] = packed
                changed.append(key + ".weight")
                metrics.append(
                    {"weight": key + ".weight", "proxy_errors": errors, "parts": count}
                )
                logger.info(
                    "packed YAQA block {}/{} {} proxy={}",
                    index + 1,
                    len(blocks),
                    name,
                    errors,
                )
    return {
        "config": asdict(config),
        "changed_weights": changed,
        "calibration_samples": config.samples,
        "calibration_manifest_sha256": manifest_hash,
        "calibration_directory": directory.digest,
        "codebook_sha256": codebook_hash,
        "fisher_target": selected,
        "inactive_layer_policy": config.inactive_layer,
        "inactive_weights": [name + ".weight" for name in inactive],
        "layer_metrics": metrics,
        "algorithm": "qtip+yaqa",
        "qkv_handling": "independent Q/K/V circular trellis partitions",
        "scope": "encoder Linear weights only",
        **getattr(objective, "provenance", {}),
    }
