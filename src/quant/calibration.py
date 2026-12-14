"""Collect representative native calls and solve each projection once."""

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import islice
from typing import Any

import torch

from .models import ASSETS, SIGNATURES
from .naive.runtime import fingerprint
from .packed_encoder.artifact import encode_payload

Objective = Callable[[Any, dict[str, torch.Tensor]], torch.Tensor]


@dataclass
class Inputs:
    calls: list[dict[str, Any]]
    digest: str


def collect(
    encoder: str, samples: Iterable[dict[str, torch.Tensor]], limit: int
) -> Inputs:
    key, layout = SIGNATURES[encoder]
    calls = []
    digest = sha256()
    for sample in islice(samples, limit):
        if key not in sample or set(sample) - (
            {key, "masks"} if key == "clips" else {key}
        ):
            raise ValueError(f"Expected {key} ({layout}) and supported optional masks")
        values = {k: v.detach().cpu().contiguous().clone() for k, v in sample.items()}
        x = values[key]
        if (
            x.ndim != len(layout)
            or x.shape[layout.index("C")] != 3
            or not x.is_floating_point()
            or not torch.isfinite(x).all()
        ):
            raise ValueError(f"Expected finite {layout} RGB inputs")
        digest.update(fingerprint(values).encode())
        calls.append(
            {"args": (values.pop(key).float(),), "kwargs": values, "names": [key]}
        )
    if not calls:
        raise ValueError("No calibration samples")
    return Inputs(calls, digest.hexdigest())


def solve(
    model: torch.nn.Module,
    target: str,
    method: str,
    data: Inputs,
    seed: int,
    options: dict[str, Any],
    objective: Objective | None,
) -> tuple[dict, dict, list[str]]:
    count = len(data.calls)
    common = {"samples": count, "seed": seed}
    if method == "smoothquant":
        from .activation_quantization import linear_modules
        from .smoothquant import SmoothQuantConfig
        from .smoothquant.adapter import _collect_scales
        from .smoothquant.real import pack_encoder
        from .smoothquant.runtime import SCALE_BUFFER, descriptor

        cfg = SmoothQuantConfig(**common, **options)
        modules = linear_modules(model)
        scales, _ = _collect_scales(model, modules, data.calls, cfg)
        names = sorted(scales)
        meta = {
            "config": asdict(cfg),
            "activation_quantization": descriptor(names, cfg),
            "changed_weights": [n + ".weight" for n in names],
            "inactive_linears": sorted(set(modules) - set(names)),
        }
        packed = pack_encoder(
            model, meta, {n + "." + SCALE_BUFFER: s for n, s in scales.items()}
        )
    elif method == "wush":
        from .wush import WUSHConfig
        from .wush.pipeline import quantize
        from .wush.real import pack_encoder

        meta = quantize(model, WUSHConfig(**common, **options), data, target)
        packed = pack_encoder(model, meta, model.state_dict())
        names = [n.removesuffix(".weight") for n in meta["changed_weights"]]
    elif method == "wush-qtip":
        from .wush_qtip.adapter import export

        meta, packed = export(model, target, data, **common)
        names = meta["activation_stage"]["linear_paths"]
    else:
        if method == "gptaq":
            from .gptaq import GPTAQConfig
            from .gptaq.pipeline import quantize

            cfg = GPTAQConfig(**common, **options)
            payload = {"layers": quantize(model, cfg, data, target)}
            meta = {"config": asdict(cfg)}
        else:
            from .qtip import QTIPConfig
            from .yaqa.real_quant import quantize

            cfg = QTIPConfig(
                **common,
                **options,
                codebook=str(ASSETS / "jepa-w2.pt"),
                fisher_target="encoder",
            )
            meta, payload = quantize(model, cfg, data, target, objective)
            meta["config"]["codebook"] = "jepa-w2.pt"
        names = sorted(payload["layers"])
        meta["payload"], packed = encode_payload(payload)
    return meta, packed, sorted(names)
