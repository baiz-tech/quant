"""Native base encoders without downstream heads."""

from pathlib import Path

import torch
from safetensors.torch import load_file

ASSETS = Path(__file__).resolve().parents[1] / "assets"
SIGNATURES = {
    "dinov2-vitl": ("x", "BCHW"),
    "dinov3-vitl16": ("pixel_values", "BCHW"),
    "vjepa2-vitl": ("pixel_values_videos", "BTCHW"),
    "vjepa21-vitl": ("clips", "BCTHW"),
}


def build(encoder: str) -> torch.nn.Module:
    if encoder == "dinov2-vitl":
        import timm

        model = timm.create_model(
            "vit_large_patch14_dinov2.lvd142m", pretrained=False, dynamic_img_size=True
        )
        model.forward = model.forward_features
    elif encoder == "vjepa21-vitl":
        from .vjepa2_1.vision_transformer import vit_large

        model = vit_large(
            img_size=(384, 384),
            num_frames=64,
            patch_size=16,
            tubelet_size=2,
            use_sdpa=True,
            use_rope=True,
            img_temporal_dim_size=1,
            uniform_power=False,
            interpolate_rope=True,
        )
    elif encoder == "vjepa2-vitl":
        from transformers import VJEPA2Config
        from transformers.models.vjepa2.modeling_vjepa2 import VJEPA2Encoder

        config = VJEPA2Config.from_json_file(ASSETS / "vjepa2.json")
        config.frames_per_clip = 64
        config._attn_implementation = "sdpa"
        model = VJEPA2Encoder(config)
    elif encoder == "dinov3-vitl16":
        from transformers import AutoModel, DINOv3ViTConfig

        config = DINOv3ViTConfig.from_json_file(ASSETS / "dinov3.json")
        model = AutoModel.from_config(config, attn_implementation="sdpa")
    else:
        raise ValueError(f"Unknown architecture {encoder}")
    return model.eval()


def source(encoder: str, checkpoint: str | Path) -> torch.nn.Module:
    path = Path(checkpoint)
    if path.is_dir():
        path = path / (
            "encoder-ema.pt"
            if encoder == "vjepa21-vitl" and (path / "encoder-ema.pt").exists()
            else "model.safetensors"
        )
    if path.suffix == ".pt":
        raw = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        state = {
            k.removeprefix("module.backbone."): v
            for k, v in raw.get("ema_encoder", raw).items()
        }
    else:
        state = load_file(path)
        if encoder == "vjepa2-vitl" and any(k.startswith("encoder.") for k in state):
            state = {
                k.removeprefix("encoder."): v
                for k, v in state.items()
                if k.startswith("encoder.")
            }
    model = build(encoder)
    model.load_state_dict(state, strict=True)
    return model
