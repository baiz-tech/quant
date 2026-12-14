# Third-party code and assets

Quant uses [GPL-3.0-only](LICENSE) for its own code and the combined program.
Upstream licenses continue to apply to their respective components.
Preserve the original headers, license texts and author lists.

## Source inventory

Paths are relative to [src/quant](src/quant). Revisions identify the upstream
checkouts reviewed for this integration.

| Upstream | Local scope | License and attribution |
| --- | --- | --- |
| [QTIP](https://github.com/Cornell-RelaxML/qtip) (`e90c668`) and [YAQA](https://github.com/Cornell-RelaxML/yaqa-quantization) (`f950872`) | `qtip/_reference` via jepa/qtip_lib, trellis and rounding adaptations, `kernels/qtip_decode/decode.cu` | [GPLv3](src/quant/qtip/_reference/LICENSE). The decoder explicitly specifies GPL-3.0-only. |
| [WUSH](https://github.com/IST-DASLab/WUSH) (`0b69f66`) | `wush` and the MXFP4 activation stage | [Apache-2.0](src/quant/wush/LICENSE) |
| WUSH CUDA and QUTLASS | `kernels/wush_mxfp4` and related MXFP4 adaptations | [Apache-2.0](src/quant/kernels/wush_mxfp4/LICENSE). Preserve Roberto L. Castro's notices and NVIDIA notices on embedded CUTLASS extensions. |
| [GPTQModel](https://github.com/ModelCloud/GPTQModel) (`42c5bca11`) and [Marlin](https://github.com/IST-DASLab/marlin) | `kernels/marlin` | [Apache-2.0](src/quant/kernels/marlin/LICENSE). Retain ModelCloud.ai, qubitium and Elias Frantar notices. |
| [CUTLASS](https://github.com/NVIDIA/cutlass) (`b2ca083`) | `kernels/cutlass` and derived headers in MXFP4 kernels | [BSD-3-Clause](src/quant/kernels/cutlass/LICENSE.txt), NVIDIA Corporation and affiliates |
| [Fast Hadamard Transform](https://github.com/Dao-AILab/fast-hadamard-transform) (`e7706fa`) | `kernels/qtip_fht` | [BSD-3-Clause](src/quant/kernels/qtip_fht/LICENSE), [authors](src/quant/kernels/qtip_fht/AUTHORS) |
| [V-JEPA Policy](https://github.com/breez3young/VJEPA-Policy) (`d0e75c4`) | `models/backbone` and `models/vjepa2_1` | [MIT](src/quant/models/LICENSE), Meta Platforms, Inc. and affiliates. Preserve the Facebook and Meta notices in the source files. |

## Integration changes

On 2026-12-12 the standalone integration moved imports under `quant`,
adapted the QTIP and YAQA routines to packed encoder projections, connected
WUSH calibration to MXFP4 packing, adjusted CUDA build paths and dispatch,
and isolated the V-JEPA 2.1 backbone from the policy. The Git history tracks
file-level modifications.

The parent project's GPTAQ implementation notes identify
[GPTAQ](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ)
at `d6bd2e4` as an algorithm reference. They describe implementing its
formulas over the local GPTQ core without copying upstream source files.
That checkout has no top-level license. No permission to redistribute
the upstream GPTAQ repository is implied.

## Data and redistribution

Check the following items separately before a public source or wheel release.

- `assets/jepa-w2.pt` is the W2 codebook used during calibration. Its SHA-256
  is `2a62e6ffab8b3e8334a1b0e7ae8b69fdb155fb0aa31d9bc1e9f819038353a6db`.
  It matches the parent cache entry `cache/qtip-yaqa/codebooks/jepa-w2.pt`.
  Parent documentation traces it to `jepa/.repro/kmeans_9_2.pt`. No separate
  redistribution grant was found with the cached file. Verify permission
  before distributing this file or packs containing its lookup table.
- `assets/dinov3.json` and `assets/vjepa2.json` describe model architectures.
  Verify the source model terms for bundled configuration and label data.
- Checkpoints, calibration samples, policy weights and simulator assets are
  supplied separately. Check the applicable model and dataset terms before
  sharing a derived pack. Installed dependencies retain their own licenses.

See [GPLv3 sections 4–6](https://www.gnu.org/licenses/gpl-3.0.html#section4)
and the [Apache Software Foundation compatibility guidance](https://apache.org/licenses/GPL-compatibility.html).
