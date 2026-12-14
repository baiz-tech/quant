#include <pybind11/stl.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
void launch_yaqa_epi(const void*,const signed char*,void*,int,int,int,int,bool,const void*,cudaStream_t);
torch::Tensor yaqa_transform(torch::Tensor x,torch::Tensor signs,int threads,bool pre,std::optional<torch::Tensor> bias) {
    const c10::cuda::CUDAGuard device_guard(x.device());
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && signs.is_cuda() && signs.is_contiguous() &&
      x.device()==signs.device() && signs.scalar_type()==at::kChar);
    auto w=x.size(-1);
    TORCH_CHECK((w==1024 || w==2048 || w==4096) && signs.numel()==w);
    TORCH_CHECK(threads==32 || threads==64 || threads==128);
    int dtype=x.scalar_type()==at::kFloat ? 0 : x.scalar_type()==at::kBFloat16 ? 1 : x.scalar_type()==at::kHalf ? 2 : -1;
    TORCH_CHECK(dtype>=0);
    if(bias) TORCH_CHECK(bias->device()==x.device() && bias->is_contiguous() &&
        bias->scalar_type()==x.scalar_type() && bias->numel()==w);
    auto out=torch::empty_like(x);
    launch_yaqa_epi(x.data_ptr(),signs.data_ptr<int8_t>(),out.data_ptr(),x.numel()/w,w,threads,dtype,pre,bias ? bias->data_ptr() : nullptr,at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("transform",&yaqa_transform);}
