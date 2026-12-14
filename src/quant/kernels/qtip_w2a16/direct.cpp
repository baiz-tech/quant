#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

void launch_w2_mixed(const void*, const signed char*, void*, int, int, bool, int, const void*, cudaStream_t);

torch::Tensor mixed(torch::Tensor x, torch::Tensor signs, bool pre) {
    TORCH_CHECK(x.is_cuda() && signs.device() == x.device() &&
                x.is_contiguous() && signs.is_contiguous() && signs.scalar_type() == at::kChar);
    TORCH_CHECK(x.scalar_type() == (pre ? at::kFloat : at::kBFloat16));
    const auto width = x.size(-1);
    TORCH_CHECK((width == 1024 || width == 2048 || width == 4096) && signs.numel() == width);
    const c10::cuda::CUDAGuard guard(x.device());
    auto out = torch::empty_like(x, x.options().dtype(pre ? at::kBFloat16 : at::kFloat));
    if (x.numel() != 0) {
        launch_w2_mixed(x.data_ptr(), signs.data_ptr<int8_t>(), out.data_ptr(),
                        x.numel() / width, width, pre, width, nullptr, at::cuda::getCurrentCUDAStream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

void finish(torch::Tensor x, torch::Tensor signs, torch::Tensor out, int offset,
            std::optional<torch::Tensor> bias) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == at::kBFloat16);
    TORCH_CHECK(out.device() == x.device() && out.is_contiguous() && out.scalar_type() == at::kFloat);
    TORCH_CHECK(signs.device() == x.device() && signs.is_contiguous() && signs.scalar_type() == at::kChar);
    const auto width = x.size(-1), stride = out.size(-1);
    TORCH_CHECK((width == 1024 || width == 2048 || width == 4096) && signs.numel() == width);
    TORCH_CHECK(out.numel() / stride == x.numel() / width && offset >= 0 && offset + width <= stride);
    if (bias) {
        TORCH_CHECK(bias->device() == x.device() && bias->is_contiguous() &&
                    bias->scalar_type() == at::kBFloat16 && bias->numel() == width);
    }
    const c10::cuda::CUDAGuard guard(x.device());
    if (x.numel() != 0) {
        launch_w2_mixed(x.data_ptr(), signs.data_ptr<int8_t>(), out.data_ptr<float>() + offset,
                        x.numel() / width, width, false, stride,
                        bias ? bias->data_ptr() : nullptr, at::cuda::getCurrentCUDAStream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("transform", &mixed);
    m.def("finish", &finish);
}
