#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

void decode_cuda(const uint16_t*, const float*, void*, int, int, float, int, cudaStream_t);

torch::Tensor decode(torch::Tensor codes, torch::Tensor lut, int rows, int cols,
                     double scale, c10::ScalarType dtype) {
    TORCH_CHECK(rows > 0 && cols > 0 && rows % 16 == 0 && cols % 16 == 0);
    TORCH_CHECK(codes.is_cuda() && codes.is_contiguous() && codes.scalar_type() == at::kShort);
    TORCH_CHECK(lut.device() == codes.device() && lut.is_contiguous() &&
                lut.scalar_type() == at::kFloat && lut.numel() == 1024);
    TORCH_CHECK(codes.numel() == int64_t(rows) * cols / 8);
    TORCH_CHECK(dtype == at::kHalf || dtype == at::kBFloat16 || dtype == at::kFloat);
    c10::cuda::CUDAGuard guard(codes.device());
    auto out = torch::empty({rows, cols}, codes.options().dtype(dtype));
    int tiles = rows / 16 * (cols / 16);
    const int type = dtype == at::kFloat ? 0 : (dtype == at::kHalf ? 1 : 2);
    decode_cuda(reinterpret_cast<const uint16_t*>(codes.data_ptr<int16_t>()),
                lut.data_ptr<float>(), out.data_ptr(), cols, tiles, scale, type,
                at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decode", &decode);
}
