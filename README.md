# Quant

Quant compresses the linear layers of four ViT-L vision encoders and runs the
resulting models as PyTorch modules. Use it to replace the visual backbone
inside a policy while keeping the original image processing, predictor and
action head. Each pack contains everything needed to reconstruct the encoder
offline, including the patch projection and normalization weights.

[Installation](#installation) · [Load a pack](#load-a-pack) · [Build a pack](#build-a-pack) · [Policy integration](#policy-integration) · [License](#license)

## Supported encoders

Supply preprocessed floating-point RGB tensors. Use the normalization, frame
sampling and crop policy of the source checkpoint. Quant does not decode
images or videos. The shapes below are the inputs used for validation.

| Encoder ID | Calibration key | Tested shape | Forward result |
| --- | --- | --- | --- |
| `dinov2-vitl` | `x` | `[1, 3, 224, 224]` | Feature tensor |
| `dinov3-vitl16` | `pixel_values` | `[1, 3, 224, 224]` | `.last_hidden_state` |
| `vjepa2-vitl` | `pixel_values_videos` | `[1, 16, 3, 256, 256]` | `.last_hidden_state` |
| `vjepa21-vitl` | `clips`, optional `masks` | `[2, 3, 10, 224, 224]`, masks `[2, 196]` | Latent tensor |

V-JEPA 2 takes frames before channels. V-JEPA 2.1 takes channels before
frames. Both image encoders use channels first. The returned token features
have shape `[batch, tokens, 1024]` for the tested inputs.

## Quantization methods

All five methods work with all four encoders. Choose the method when building
the pack. The loader reads it from the manifest.

| Method ID | Precision | Packed CUDA path | Measured compression |
| --- | --- | --- | ---: |
| `smoothquant` | W8A8 | Per-token INT8 activations and INT8 GEMM | 3.88–3.93× |
| `gptaq` | W4A16 | Asymmetric calibration and group-128 Marlin INT4 weights | 7.07–7.29× |
| `wush` | W4A4 | Group transforms and QUTLASS MXFP4 GEMM | 6.19–6.34× |
| `qtip-yaqa` | W2A16 | Fisher-guided rounding and QTIP trellis decoding | 14.05–15.05× |
| `wush-qtip` | W2A4 | WUSH MXFP4 activations and QTIP trellis weights | 10.86–11.32× |

Compression compares the FP32 encoder tensor bytes with the entire
`model.safetensors` file, including scales, transforms, codebooks and
unquantized tensors. W2A4 uses input Hessians after the WUSH activation
stage. W2A16 uses YAQA with encoder probes or a custom scalar objective.

## Installation

From the repository root, use Python 3.11 or later and a matching pair of
PyTorch and torchvision builds. The tested environment uses Python 3.11.18,
torch 2.10.0+cu128, torchvision 0.25.0, Transformers 5.2.0 and timm 1.0.22.

```bash
python -m pip install -e .
quant --help
```

The packed CUDA backend targets SM120. Validation used an NVIDIA RTX PRO 5000
Blackwell with CUDA 12.8 and BF16 autocast. Install a matching CUDA toolkit
with `nvcc`, a C++ compiler and a writable extension cache. The first call
can take several minutes while PyTorch and Ninja build the kernels.

## Load a pack

A pack is a directory with two files. `manifest.json` records the architecture,
layer names, tensor layout, calibration settings, source fingerprint and
checksums. `model.safetensors` contains the packed and native tensors.
The original checkpoint and calibration batches are only needed to build a pack.

The following example uses a DINOv3 pack and a preprocessed batch from the
next section.

```python
import torch
from safetensors.torch import load_file

from quant import load_encoder

encoder = load_encoder("packs/dinov3-int8", device="cuda:0", backend="auto")
pixels = load_file("calib/batch-000.safetensors")["pixel_values"]
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    features = encoder(pixel_values=pixels.to("cuda:0")).last_hidden_state
print(features.shape)
```

- `backend="auto"` selects the packed backend on SM120 and reference decoding on CPU.
- `backend="cuda"` requires an SM120 CUDA device. Unsupported GPUs raise an error in auto and CUDA modes.
- `backend="reference"` decodes the pack with PyTorch on CPU or CUDA. Use `device="cpu"` and FP32 inputs for a CPU check. Reference decoding can require substantially more memory than the on-disk file.

## Build a pack

Use a checkpoint directory containing `model.safetensors` or, for V-JEPA 2.1,
`encoder-ema.pt`. A direct checkpoint file path also works. The architecture
must match the selected encoder ID.

### Prepare calibration batches

Save each preprocessed batch as a safetensors file. This example assumes
`calibration_loader` yields dictionaries containing DINOv3 image tensors.

```python
import json
from itertools import islice
from pathlib import Path

from safetensors.torch import save_file

root = Path("calib")
root.mkdir(exist_ok=True)
samples = []
for i, batch in enumerate(islice(calibration_loader, 32)):
    name = f"batch-{i:03d}.safetensors"
    pixels = batch["pixel_values"].detach().cpu().contiguous()
    save_file({"pixel_values": pixels}, root / name)
    samples.append({"file": name})
(root / "manifest.json").write_text(json.dumps({"samples": samples}, indent=2))
```

The manifest resolves paths relative to its directory. Each file must stay
inside that directory. The `--samples` limit counts batches. For masked
V-JEPA 2.1 inputs, store `clips` and `masks` together in each file.

### Export from the CLI

```bash
quant quantize --encoder dinov3-vitl16 --method smoothquant \
  --checkpoint checkpoints/dinov3 --calibration calib/manifest.json \
  --samples 32 --seed 7 --device cuda:0 --output packs/dinov3-int8

quant inspect packs/dinov3-int8
```

To reuse calibration decisions, split the export into two commands. Packing
checks the checkpoint fingerprint before restoring the native tensors.
Choose a new output directory for each export. Existing outputs are protected.

```bash
quant calibrate --encoder dinov3-vitl16 --method smoothquant \
  --checkpoint checkpoints/dinov3 --calibration calib/manifest.json \
  --output states/dinov3-int8

quant pack --checkpoint checkpoints/dinov3 \
  --calibration-state states/dinov3-int8 --output packs/dinov3-split
```

Pass `--config settings.json` to `quantize` or `calibrate` for method options.
A SmoothQuant example is `{"version": 1, "options": {"alpha": 0.5}}`.

### Export from Python

Stream tensor dictionaries directly when the inputs are already in memory.

```python
from quant import quantize

path = quantize(
    encoder="dinov3-vitl16",
    checkpoint="checkpoints/dinov3",
    method="smoothquant",
    samples=({"pixel_values": b["pixel_values"]} for b in calibration_loader),
    max_samples=32,
    seed=7,
    device="cuda:0",
    output="packs/dinov3-python",
)
```

For a split export, call `calibrate()`, save the returned state with
`state.save(path)`, and pass `CalibrationState.load(path)` to `pack()`.
Only `qtip-yaqa` accepts a custom `objective(encoder_output, inputs)`.
It must return a differentiable scalar.

## Policy integration

Build a pack from the same encoder weights used by the policy. For the
tested V-JEPA Policy checkpoint, replace the V-JEPA 2.1 backbone after
initialization and before the first inference call. Keep the camera
adapter when the policy wraps its backbone.

```python
from quant import load_encoder

owner = policy.encoder if hasattr(policy.encoder, "encoder") else policy
backbone = load_encoder("packs/vjepa21-w2a4", device="cuda:0", backend="cuda")
backbone._vjepa_policy_training_false = True
owner.encoder = backbone
```

## License

Quant is licensed under the [GNU General Public License, version 3 only](LICENSE)
(`GPL-3.0-only`). See [third-party notices](THIRD_PARTY_NOTICES.md) for
component licenses, attribution and the provenance of the bundled W2 codebook.
Verify rights to redistribute the codebook, model metadata and any derived
weights before publishing them. Model checkpoints and datasets are supplied
separately.
