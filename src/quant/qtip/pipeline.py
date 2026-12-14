"""Shared encoder export pipeline for QTIP and combined QTIP+YAQA."""

from dataclasses import asdict

import torch
from loguru import logger
from torch import Tensor
from torch.nn import Module

from quant.calibrated.blocks import block_list, first_output, layout
from quant.calibrated.pipeline import capture_blocks, load_calibration, replay
from quant.calibration import Inputs, Objective
from quant.qtip.quantize import QTIPConfig
from quant.yaqa.fisher import (
    FisherCollector,
    classification_loss,
    probe_loss,
    split_linear,
)
from quant.yaqa.packed_round import _round_weight

from .quantize import load_codebook


def _hidden(output: object) -> Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (list, tuple)):
        if not output:
            raise ValueError("Empty encoder output")
        return torch.cat([_hidden(value).reshape(-1) for value in output])
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    return first_output(output)


def collect_fisher(
    encoder: Module,
    calls: list[dict[str, object]],
    target: str,
    config: QTIPConfig,
    objective: Objective | None = None,
) -> tuple[dict, str]:
    selected = config.fisher_target
    if selected == "auto":
        selected = (
            "classification_ce"
            if target.startswith(("vjepa2-", "dinov3-"))
            else "action"
        )
    if selected != "encoder" and objective is None:
        raise ValueError(
            f"{target} requires a {selected} task-context replay adapter; refusing encoder fallback"
        )
    device = next(encoder.parameters()).device
    rng = torch.Generator(device=device).manual_seed(config.seed + 713)
    parameters = list(encoder.parameters())
    flags = [p.requires_grad for p in parameters]
    for p in parameters:
        p.requires_grad_(False)
    try:
        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            FisherCollector(encoder, device) as collector,
        ):
            for index, call in enumerate(calls):
                for probe in range(config.fisher_probes):
                    if selected == "encoder":

                        def requires_input(value: object) -> object:
                            if isinstance(value, torch.Tensor):
                                value = value.detach().clone().to(device)
                                if value.is_floating_point():
                                    value.requires_grad_(True)
                                return value
                            if isinstance(value, (tuple, list)):
                                return type(value)(requires_input(v) for v in value)
                            if isinstance(value, dict):
                                return {k: requires_input(v) for k, v in value.items()}
                            return value

                        args = requires_input(call["args"])
                        kwargs = requires_input(call["kwargs"])
                        raw = encoder(*args, **kwargs)
                        if objective is not None:
                            loss = objective(
                                raw,
                                dict(zip(call["names"], args, strict=True)) | kwargs,
                            )
                            if loss.ndim or not torch.isfinite(loss):
                                raise ValueError("Expected finite scalar loss")
                            loss.backward()
                            continue
                        output = _hidden(raw)
                    else:
                        output = objective(call, index, selected)
                    loss = (
                        classification_loss(output, rng)
                        if selected == "classification_ce"
                        else probe_loss(output, rng)
                    )
                    loss.backward()
                logger.info("YAQA {} Fisher {}/{}", selected, index + 1, len(calls))
            collector.validate(allow_missing=config.inactive_layer != "error")
        return collector.factors, selected
    finally:
        for parameter, flag in zip(parameters, flags, strict=True):
            parameter.requires_grad_(flag)


def quantize(
    encoder: Module,
    method: str,
    config: QTIPConfig,
    directory: Inputs,
    target: str,
    objective: Objective | None = None,
    *,
    packed_layers: dict[str, list] | None = None,
) -> dict:
    if packed_layers is None or method != "qtip":
        raise ValueError("Packed layer collection here supports QTIP only")
    calls, manifest_hash = load_calibration(directory, target, config.samples)
    prefix, blocks = block_list(encoder)
    device = next(encoder.parameters()).device
    codebook, codebook_hash = load_codebook(config, device)
    changed = []
    metrics = []
    inputs, contexts = capture_blocks(encoder, blocks, calls, device)
    del calls
    with torch.no_grad():
        for index, block in enumerate(blocks):
            spec = layout(block)
            names = [name for group in spec.gptq_groups for name in group]
            if method == "qtip":
                hessians = {}
                handles = []
                for name in names:
                    layer = block.get_submodule(name)
                    hessians[name] = torch.zeros(
                        layer.in_features,
                        layer.in_features,
                        dtype=torch.float64,
                        device=device,
                    )

                    def capture(
                        module: Module,
                        args: tuple[object, ...],
                        name: str = name,
                        hessians: dict[str, Tensor] = hessians,
                    ) -> None:
                        x = args[0].detach().reshape(-1, args[0].shape[-1]).double()
                        hessians[name].addmm_(x.T, x)

                    handles.append(layer.register_forward_pre_hook(capture))
                try:
                    replay(block, inputs, contexts[index], device)
                finally:
                    for handle in handles:
                        handle.remove()
            for linear_index, name in enumerate(names):
                layer = block.get_submodule(name)
                key = f"{prefix}.{index}.{name}"
                count = split_linear(name, layer)
                parts = []
                codes, errors = [], []
                for part_index, weight in enumerate(
                    layer.weight.detach().chunk(count, dim=0)
                ):
                    seed = config.seed + index * 100 + linear_index * 3 + part_index
                    rounded, error = _round_weight(
                        weight,
                        hessians[name],
                        codebook,
                        config,
                        seed=seed,
                        packed=codes,
                    )
                    if len(codes) == part_index:
                        codes.append(None)
                    parts.append(rounded)
                    errors.append(error)
                if packed_layers is not None:
                    packed_layers[key] = codes
                layer.weight.copy_(torch.cat(parts))
                changed.append(key + ".weight")
                metrics.append(
                    {"weight": key + ".weight", "proxy_errors": errors, "parts": count}
                )
                if method == "qtip":
                    hessians.pop(name)
                logger.info(
                    "{} block {}/{} {} proxy={}",
                    method,
                    index + 1,
                    len(blocks),
                    name,
                    errors,
                )
            if method == "qtip":
                inputs = replay(block, inputs, contexts[index], device)
    return {
        "config": asdict(config),
        "changed_weights": changed,
        "calibration_samples": config.samples,
        "calibration_manifest_sha256": manifest_hash,
        "calibration_directory": directory.digest,
        "codebook_sha256": codebook_hash,
        "fisher_target": None,
        "inactive_layer_policy": None,
        "inactive_weights": [],
        "layer_metrics": metrics,
        "algorithm": "qtip",
        "qkv_handling": "independent Q/K/V partitions; concatenate reconstructed weights",
        "scope": "encoder Linear weights only",
        **getattr(objective, "provenance", {}),
    }
