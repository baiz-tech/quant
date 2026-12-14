#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>

template <int P, int W, int B, int R=1>
__global__ void post(const __nv_bfloat16* x, const int8_t* signs,
                     const __nv_bfloat16* bias, __nv_bfloat16* out,
                     int rows) {
    constexpr int CH = W / B;
    const int lane = threadIdx.x % B;
    const int row = blockIdx.x * R + threadIdx.x / B;
    if (row >= rows) return;
    const int part = blockIdx.y;
    const unsigned input = (part * rows + row) * W;
    const unsigned output = (row * P + part) * W;
    float data[CH];
    __shared__ float scratch[W];
    #pragma unroll
    for (int c=0;c<CH;++c)
        data[c] = __bfloat162float(x[input+c*B+lane]);
    #pragma unroll
    for (int bit=1;bit<32;bit*=2) {
        #pragma unroll
        for (int c=0;c<CH;++c) {
            float a=data[c], b=__shfl_xor_sync(0xffffffff,a,bit);
            data[c] = (lane & bit) ? b-a : a+b;
        }
    }
    #pragma unroll
    for (int bit=32;bit<B;bit*=2) {
        #pragma unroll
        for (int c=0;c<CH;++c)
            scratch[c*B+lane]=data[c];
        __syncthreads();
        #pragma unroll
        for (int c=0;c<CH;++c) {
            float a=data[c],b=scratch[c*B+(lane ^ bit)];
            data[c] = (lane & bit) ? b-a : a+b;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int bit=1;bit<CH;bit*=2) {
        #pragma unroll
        for (int c=0;c<CH;++c) {
            if (!(c & bit)) {
                float a=data[c], b=data[c^bit];
                data[c] = a+b;
                data[c^bit] = a-b;
            }
        }
    }
    #pragma unroll
    for (int c=0;c<CH;++c) {
        int col=c*B+lane;
        int channel=part*W+col;
        float scale = W==1024 ? .03125f : .015625f;
        __nv_bfloat16 cast=__float2bfloat16_rn(data[c]*scale*signs[channel]);
        if (bias)
            cast=__float2bfloat16_rn(__bfloat162float(cast)+__bfloat162float(bias[channel]));
        out[output+col]=cast;
    }
}

at::Tensor combine(const at::Tensor& value,const at::Tensor& signs,
                   const std::optional<at::Tensor>& bias, int64_t config) {
    TORCH_CHECK(value.is_cuda() && value.is_contiguous() && value.dim()==3);
    TORCH_CHECK(signs.is_contiguous() && signs.device()==value.device());
    TORCH_CHECK(signs.scalar_type()==at::kChar && value.scalar_type()==at::kBFloat16);
    auto p=value.size(0), m=value.size(1), n=value.size(2);
    TORCH_CHECK((p==1 && (n==1024 || n==4096)) || (p==3 && n==1024));
    TORCH_CHECK(signs.numel()==p*n);
    if (bias) TORCH_CHECK(bias->is_contiguous() && bias->device()==value.device() &&
                          bias->scalar_type()==at::kBFloat16 && bias->numel()==p*n);
    c10::cuda::CUDAGuard device_guard(value.device());
    auto out=at::empty({m,p*n},value.options());
    if (!m) return out;
    auto x=reinterpret_cast<const __nv_bfloat16*>(value.data_ptr());
    auto s=signs.data_ptr<int8_t>();
    auto b=bias ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr()) : nullptr;
    auto y=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    auto stream=at::cuda::getCurrentCUDAStream();
    dim3 grid(m,p);
    if(n==4096) {
        if(config==64) post<1,4096,64><<<grid,64,0,stream>>>(x,s,b,y,m);
        else if(config==256) post<1,4096,256><<<grid,256,0,stream>>>(x,s,b,y,m);
        else post<1,4096,128><<<grid,128,0,stream>>>(x,s,b,y,m);
    } else {
        if (config==2 || config==4 || config==8) {
#define GROUP(P,R) post<P,1024,32,R><<<dim3((m+R-1)/R,P),32*R,0,stream>>>(x,s,b,y,m)
            if (p==3) {
                if(config==2) GROUP(3,2);
                else if(config==4) GROUP(3,4);
                else GROUP(3,8);
            } else {
                if(config==2) GROUP(1,2);
                else if(config==4) GROUP(1,4);
                else GROUP(1,8);
            }
#undef GROUP
        } else if(config==64) {
            if(p==3) post<3,1024,64><<<grid,64,0,stream>>>(x,s,b,y,m);
            else post<1,1024,64><<<grid,64,0,stream>>>(x,s,b,y,m);
        } else {
            if(p==3) post<3,1024,32><<<grid,32,0,stream>>>(x,s,b,y,m);
            else post<1,1024,32><<<grid,32,0,stream>>>(x,s,b,y,m);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
