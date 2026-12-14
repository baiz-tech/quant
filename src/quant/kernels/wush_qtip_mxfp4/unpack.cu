#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>

__global__ void unpack_mx(const uint8_t* packed, const uint8_t* scales,
                          float* output, int64_t count) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    constexpr float levels[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    uint8_t pair = packed[i];
    float scale = ldexpf(1.f, int(scales[i / 16]) - 127) * (1.f / 3.f);
    const auto low = pair & 15;
    const auto high = pair >> 4;
    output[2 * i] = copysignf(levels[low & 7], (low & 8) ? -scale : scale) * scale;
    output[2 * i + 1] = copysignf(levels[high & 7], (high & 8) ? -scale : scale) * scale;
}

at::Tensor unpack(const at::Tensor& packed, const at::Tensor& scale_bytes) {
    TORCH_CHECK(packed.is_cuda() && scale_bytes.device() == packed.device());
    TORCH_CHECK(packed.is_contiguous() && scale_bytes.is_contiguous());
    TORCH_CHECK(packed.scalar_type() == at::kByte && scale_bytes.scalar_type() == at::kByte);
    TORCH_CHECK(packed.dim() == 2 && scale_bytes.dim() == 2 && packed.size(1) % 16 == 0);
    TORCH_CHECK(scale_bytes.size(0) >= packed.size(0) && scale_bytes.size(1) == packed.size(1) / 16);
    c10::cuda::CUDAGuard guard(packed.device());
    auto output = at::empty({packed.size(0), packed.size(1) * 2}, packed.options().dtype(at::kFloat));
    if (packed.numel()) {
        unpack_mx<<<(packed.numel() + 255) / 256, 256, 0,
                    at::cuda::getCurrentCUDAStream()>>>(
            packed.data_ptr<uint8_t>(), scale_bytes.data_ptr<uint8_t>(),
            output.data_ptr<float>(), packed.numel());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return output;
}
