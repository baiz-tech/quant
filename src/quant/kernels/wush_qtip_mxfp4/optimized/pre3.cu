#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>

template <bool Shared>
__global__ void mx_qkv(const uint8_t* bytes, const uint8_t* scales,
                       const int8_t* signs, __nv_bfloat16* output, int rows) {
    constexpr int width=1024;
    constexpr int chunks=32;
    constexpr float levels[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    constexpr int partitions = Shared ? 3 : 1;
    const int lane=threadIdx.x&31;
    const int rank=Shared ? 0 : threadIdx.x>>5;
    const int row=blockIdx.x;
    float data[partitions][chunks];
    #pragma unroll
    for (int c=0;c<chunks;++c) {
        unsigned col=c*32+lane;
        unsigned packed=bytes[row*(width/2)+col/2];
        unsigned code=(packed>>(4*(lane&1)))&15;
        float scale = lane==0 ? ldexpf(1.f,int(scales[row*chunks+c])-127)*(1.f/3.f) : 0.f;
        scale=__shfl_sync(0xffffffff,scale,0);
        float x=copysignf(levels[code&7],(code&8)?-1.f:1.f)*scale;
        x=__bfloat162float(__float2bfloat16_rn(x));
        #pragma unroll
        for (int j=0;j<partitions;++j)
            data[j][c]=x*signs[(rank+j)*width+col];
    }
    #pragma unroll
    for (int j=0;j<partitions;++j) {
        #pragma unroll
        for (int bit=1;bit<32;bit*=2) {
            #pragma unroll
            for (int c=0;c<chunks;++c) {
                float a=data[j][c],b=__shfl_xor_sync(0xffffffff,a,bit);
                data[j][c]=(lane&bit)?b-a:a+b;
            }
        }
        #pragma unroll
        for (int bit=1;bit<chunks;bit*=2) {
            #pragma unroll
            for (int c=0;c<chunks;++c) {
                if (!(c&bit)) {
                    float a=data[j][c],b=data[j][c^bit];
                    data[j][c]=a+b;
                    data[j][c^bit]=a-b;
                }
            }
        }
        #pragma unroll
        for (int c=0;c<chunks;++c)
            output[((rank+j)*rows+row)*width+c*32+lane]=__float2bfloat16_rn(data[j][c]*.03125f);
    }
}

at::Tensor rotate_triplet(const at::Tensor& code, const at::Tensor& scales,
                          const at::Tensor& signs, bool shared) {
    TORCH_CHECK(code.is_cuda() && scales.device()==code.device() && signs.device()==code.device());
    TORCH_CHECK(code.is_contiguous() && scales.is_contiguous() && signs.is_contiguous());
    TORCH_CHECK(code.scalar_type()==at::kByte && scales.scalar_type()==at::kByte && signs.scalar_type()==at::kChar);
    TORCH_CHECK(code.dim()==2 && code.size(1)==512 && scales.dim()==2
                && scales.size(1)==32 && scales.size(0)>=code.size(0) && signs.numel()==3072);
    c10::cuda::CUDAGuard guard(code.device());
    auto output=at::empty({3,code.size(0),1024},code.options().dtype(at::kBFloat16));
    if (!code.size(0)) return output;
    auto c=code.data_ptr<uint8_t>(),s=scales.data_ptr<uint8_t>();
    auto h=signs.data_ptr<int8_t>();
    auto y=reinterpret_cast<__nv_bfloat16*>(output.data_ptr());
    auto stream=at::cuda::getCurrentCUDAStream();
    if(shared) mx_qkv<true><<<code.size(0),32,0,stream>>>(c,s,h,y,code.size(0));
    else mx_qkv<false><<<code.size(0),96,0,stream>>>(c,s,h,y,code.size(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
