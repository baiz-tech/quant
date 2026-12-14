#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
void launch_dec3(const void*,const void*,const void*,const float*,float,float,float,void*,int,cudaStream_t);
torch::Tensor decode3(torch::Tensor a,torch::Tensor b,torch::Tensor c,torch::Tensor lut,
                     float as,float bs,float cs,c10::ScalarType dtype) {
    const c10::cuda::CUDAGuard guard(a.device());
    for(auto code:{a,b,c}) TORCH_CHECK(code.is_cuda()&&code.device()==a.device()&&code.is_contiguous()&&code.scalar_type()==at::kShort&&code.numel()==131072);
    TORCH_CHECK(lut.device()==a.device()&&lut.is_contiguous()&&lut.scalar_type()==at::kFloat&&lut.numel()==1024);
    int type=dtype==at::kFloat?0:dtype==at::kBFloat16?1:dtype==at::kHalf?2:-1;
    TORCH_CHECK(type>=0);
    auto y=torch::empty({3,1024,1024},a.options().dtype(dtype));
    launch_dec3(a.data_ptr(),b.data_ptr(),c.data_ptr(),lut.data_ptr<float>(),as,bs,cs,y.data_ptr(),type,at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("decode3",&decode3);}
