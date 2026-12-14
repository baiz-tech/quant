"""Optional fused CUDA pointwise stages around ATen INT8 GEMM."""

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
from torch import Tensor


def _target(major: int, minor: int) -> tuple[Path, str, Path]:
    source = Path(__file__).with_name("pointwise.cu")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    architecture = f"{major}{minor}"
    cache = (
        Path(os.environ.get("TORCH_EXTENSIONS_DIR", Path.home() / ".cache"))
        / "smoothquant_cuda"
    )
    return source, architecture, cache / f"pointwise-sm{architecture}-{digest}.so"


def _nvcc() -> str | None:
    path = os.environ.get("NVCC") or shutil.which("nvcc")
    if path is None and Path("/usr/local/cuda/bin/nvcc").is_file():
        return "/usr/local/cuda/bin/nvcc"
    return path


@functools.cache
def prefer_fused(major: int, minor: int) -> bool:
    """Use the tested Blackwell path when its binary or build tool is present."""
    if (major, minor) != (12, 0):
        return False
    _, _, target = _target(major, minor)
    return target.is_file() or _nvcc() is not None


@functools.cache
def library(major: int, minor: int) -> ctypes.CDLL:
    source, architecture, target = _target(major, minor)
    cache = target.parent
    cache.mkdir(parents=True, exist_ok=True)
    if not target.is_file():
        nvcc = _nvcc()
        if nvcc is None:
            raise RuntimeError("NVCC is required to build the SmoothQuant CUDA stages")
        # Concurrent workers can compile independently; only complete files are published.
        with tempfile.TemporaryDirectory(dir=cache) as work:
            output = Path(work) / target.name
            subprocess.run(
                [
                    nvcc,
                    f"-arch=sm_{architecture}",
                    "-O3",
                    "--fmad=false",
                    "-Xcompiler",
                    "-fPIC",
                    "--shared",
                    "-o",
                    str(output),
                    str(source),
                ],
                check=True,
            )
            output.replace(target)
    result = ctypes.CDLL(str(target))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    result.sq_encode.argtypes = [ptr] * 4 + [integer] * 4 + [ptr]
    result.sq_decode.argtypes = [ptr] * 5 + [integer] * 5 + [ptr]
    return result


def fused_int_mm(
    rows: Tensor,
    weight: Tensor,
    wscale: Tensor,
    input_scale: Tensor,
    bias: Tensor | None,
    padded_rows: int,
    output_dtype: torch.dtype,
    cast_bias: bool,
) -> Tensor:
    m, k = rows.shape
    n = weight.shape[0]
    rows = rows.contiguous()
    lib = library(*torch.cuda.get_device_capability(rows.device))
    codes = torch.empty((padded_rows, k), device=rows.device, dtype=torch.int8)
    scales = torch.empty(m, device=rows.device, dtype=torch.float32)
    stream = torch.cuda.current_stream(rows.device).cuda_stream
    dtype_codes = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}
    dtype_code = dtype_codes[rows.dtype]
    with torch.cuda.device(rows.device):
        error = lib.sq_encode(
            rows.data_ptr(),
            input_scale.data_ptr(),
            codes.data_ptr(),
            scales.data_ptr(),
            m,
            k,
            padded_rows,
            dtype_code,
            stream,
        )
        if error:
            raise RuntimeError(f"SmoothQuant CUDA encode launch failed: {error}")
        accum = torch._int_mm(codes, weight.T)
        output = torch.empty((m, n), device=rows.device, dtype=output_dtype)
        error = lib.sq_decode(
            accum.data_ptr(),
            scales.data_ptr(),
            wscale.data_ptr(),
            bias.data_ptr() if bias is not None else None,
            output.data_ptr(),
            m,
            n,
            dtype_codes[output_dtype],
            dtype_codes[bias.dtype] if bias is not None else 2,
            int(cast_bias),
            stream,
        )
        if error:
            raise RuntimeError(f"SmoothQuant CUDA decode launch failed: {error}")
    return output
