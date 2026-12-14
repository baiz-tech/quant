#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float decode_scalar(unsigned code, int exp, int sign) {
    constexpr float levels[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float scale = ldexpf(1.f, exp - 127) * (1.f / 3.f);
    float v = copysignf(levels[code & 7], (code & 8) ? -1.f : 1.f) * scale;
    return __bfloat162float(__float2bfloat16_rn(v)) * sign;
}

__device__ __forceinline__ float decode_bits(unsigned code, int exp, int sign) {
    // Scaling a BF16 significand by a power of two commutes with rounding
    // in the normal range. Handle zero, denormals and overflow separately.
    unsigned m = code & 7u;
    if (m && (exp < 8 || exp > 245)) return decode_scalar(code, exp, sign);
    const unsigned lo = __byte_perm(0x00ab2b00u, 0x00ab802bu, m) & 255u;
    const unsigned hi = __byte_perm(0x3f3e3e00u, 0x403f3f3fu, m) & 255u;
    unsigned val = m ? ((hi << 8) | lo) + (exp - 127) * 128 : 0;
    unsigned negative = ((code >> 3) ^ (sign < 0)) & 1u;
    return __uint_as_float((val << 16) | (negative << 31));
}

template <int Width,int Threads>
__global__ void paired_fht(const uint8_t* data,const uint8_t* scales,
   const int8_t* signs,__nv_bfloat162* out,float alpha) {
    constexpr int pairs=Width/2,N=pairs/Threads;
    int row=blockIdx.x,t=threadIdx.x,lane=t%32;
    __shared__ float shared_l[pairs],shared_h[pairs];
    float lo[N],hi[N];
    #pragma unroll
    for(int c=0;c<N;c++) {
        int p=c*Threads+t;
        unsigned byte=data[row*pairs+p];
        int exp=(lane%16==0) ? scales[row*(Width/32)+p/16] : 0;
        exp=__shfl_sync(0xffffffff,exp,0,16);
        float a=decode_bits(byte&15,exp,signs[2*p]);
        float b=decode_bits(byte>>4,exp,signs[2*p+1]);
        lo[c]=a+b;
        hi[c]=a-b;
    }
    #pragma unroll
    for(int bit=1;bit<32;bit*=2) {
        #pragma unroll
        for(int c=0;c<N;c++) {
            float a=lo[c],b=__shfl_xor_sync(0xffffffff,a,bit);
            lo[c]=(lane&bit)?b-a:a+b;
            a=hi[c]; b=__shfl_xor_sync(0xffffffff,a,bit);
            hi[c]=(lane&bit)?b-a:a+b;
        }
    }
    if constexpr (Threads>32) {
        #pragma unroll
        for(int bit=32;bit<Threads;bit*=2) {
            #pragma unroll
            for(int c=0;c<N;c++) {
                shared_l[c*Threads+t]=lo[c];
                shared_h[c*Threads+t]=hi[c];
            }
            __syncthreads();
            #pragma unroll
            for(int c=0;c<N;c++) {
                float a=lo[c],b=shared_l[c*Threads+(t^bit)];
                lo[c]=(t&bit)?b-a:a+b;
                a=hi[c]; b=shared_h[c*Threads+(t^bit)];
                hi[c]=(t&bit)?b-a:a+b;
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for(int bit=1;bit<N;bit*=2) {
        #pragma unroll
        for(int c=0;c<N;c++) if(!(c&bit)) {
            float a=lo[c],b=lo[c^bit];lo[c]=a+b;lo[c^bit]=a-b;
            a=hi[c]; b=hi[c^bit];hi[c]=a+b;hi[c^bit]=a-b;
        }
    }
    #pragma unroll
    for(int c=0;c<N;c++) out[row*pairs+c*Threads+t]=__floats2bfloat162_rn(lo[c]*alpha,hi[c]*alpha);
}

at::Tensor unpack_pair(const at::Tensor& a,const at::Tensor& sf,const at::Tensor& signs,int threads) {
    TORCH_CHECK(a.is_cuda() && a.device()==sf.device() && a.device()==signs.device());
    TORCH_CHECK(a.is_contiguous() && sf.is_contiguous() && signs.is_contiguous());
    TORCH_CHECK(a.scalar_type()==at::kByte && sf.scalar_type()==at::kByte && signs.scalar_type()==at::kChar);
    int w=signs.numel();
    TORCH_CHECK(a.dim()==2 && sf.dim()==2 && a.size(1)*2==w && sf.size(1)*32==w && sf.size(0)>=a.size(0));
    c10::cuda::CUDAGuard guard(a.device());
    auto y=at::empty({a.size(0),w},a.options().dtype(at::kBFloat16));
    if (!a.size(0)) return y;
    auto stream=at::cuda::getCurrentCUDAStream();
#define LAUNCH(W,T) paired_fht<W,T><<<a.size(0),T,0,stream>>>(a.data_ptr<uint8_t>(),sf.data_ptr<uint8_t>(),signs.data_ptr<int8_t>(),reinterpret_cast<__nv_bfloat162*>(y.data_ptr()),1.0f/std::sqrt(float(W)))
#define WIDTH(W) if (threads==32) { LAUNCH(W,32); } else if (threads==64) { LAUNCH(W,64); } else if (threads==128) { LAUNCH(W,128); } else TORCH_CHECK(false,"threads")
    if (w==1024) { WIDTH(1024); } else if (w==4096) { WIDTH(4096); } else TORCH_CHECK(false,"width");
#undef WIDTH
#undef LAUNCH
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
