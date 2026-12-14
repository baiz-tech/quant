// SPDX-License-Identifier: GPL-3.0-only
// QTIP quantlut_sym hash/sign rule, adapted from vendor/qtip.
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

template <typename T> __device__ T cast(float value);
template <> __device__ float cast(float value) { return value; }
template <> __device__ __half cast(float value) { return __float2half_rn(value); }
template <> __device__ __nv_bfloat16 cast(float value) { return __float2bfloat16_rn(value); }

template <typename scalar_t>
__global__ void decode_tiles(const uint16_t* codes, const float* lut, scalar_t* out,
                             int cols, int tiles, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tiles * 128) return;
    int tile = i / 128;
    int pair = i % 128;
    const uint16_t* tile_codes = codes + tile * 32;
    int word = pair / 4;
    int shift = (pair % 4) * 4;
    uint32_t packed = (uint32_t(tile_codes[word]) << 16) |
                      tile_codes[(word + 1) % 32];
    uint32_t state = (packed >> (16 - shift)) & 65535u;
    uint32_t hash = state * (state + 1);
    int entry = (hash >> 6) & 511;
    float sign = (hash & 32768u) ? -1.f : 1.f;
    int row = tile / (cols / 16) * 16 + pair / 8;
    int col = tile % (cols / 16) * 16 + pair % 8 * 2;
    out[row * cols + col] = cast<scalar_t>(sign * lut[entry * 2] * scale);
    out[row * cols + col + 1] = cast<scalar_t>(lut[entry * 2 + 1] * scale);
}


void decode_cuda(const uint16_t* codes, const float* lut, void* out, int cols,
                 int tiles, float scale, int dtype, cudaStream_t stream) {
    if (dtype == 0)
        decode_tiles<<<(tiles + 1) / 2, 256, 0, stream>>>(codes, lut, static_cast<float*>(out), cols, tiles, scale);
    else if (dtype == 1)
        decode_tiles<<<(tiles + 1) / 2, 256, 0, stream>>>(codes, lut, static_cast<__half*>(out), cols, tiles, scale);
    else
        decode_tiles<<<(tiles + 1) / 2, 256, 0, stream>>>(codes, lut, static_cast<__nv_bfloat16*>(out), cols, tiles, scale);
}
