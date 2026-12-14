#include <type_traits>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

template <int width, int threads, typename Input, typename Output, bool pre>
__global__ void transform(const Input* __restrict__ x, const signed char* __restrict__ signs,
                          Output* __restrict__ out, float scale, int stride, const __nv_bfloat16* bias) {
    constexpr int chunks=width/threads;
    __shared__ float shared[width];
    const int tid=threadIdx.x;
    const int row=blockIdx.x;
    float vals[chunks];
    #pragma unroll
    for(int c=0;c<chunks;++c) {
       int i=c*threads+tid;
       float a=float(x[row*width+i]);
       vals[c]=pre ? a*signs[i] : a;
    }
    #pragma unroll
    for(int bit=1;bit<32;bit*=2) {
        #pragma unroll
        for(int c=0;c<chunks;++c) {
            float a=vals[c];
            float b=__shfl_xor_sync(0xffffffff,a,bit);
            vals[c]=(tid&bit)?b-a:a+b;
        }
    }
    if constexpr (threads>32) {
        #pragma unroll
        for(int bit=32;bit<threads;bit*=2) {
            #pragma unroll
            for(int c=0;c<chunks;++c) shared[c*threads+tid]=vals[c];
            __syncthreads();
            #pragma unroll
            for(int c=0;c<chunks;++c) {
                float a=vals[c],b=shared[c*threads+(tid^bit)];
                vals[c]=(tid&bit)?b-a:a+b;
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for(int bit=1;bit<chunks;bit*=2) {
        #pragma unroll
        for(int c=0;c<chunks;++c) if(!(c&bit)) {
            float a=vals[c],b=vals[c^bit];
            vals[c]=a+b;
            vals[c^bit]=a-b;
        }
    }
    #pragma unroll
    for(int c=0;c<chunks;++c) {
       int i=c*threads+tid;
       float v=vals[c]*scale;
       if constexpr (pre) {
           out[row*stride+i] = static_cast<Output>(v);
       } else {
           float signed_value = v * signs[i];
           out[row*stride+i] = bias ? signed_value + float(bias[i]) : signed_value;
       }
    }
}


template <int W, int B, bool Pre>
void launch_mixed(const void* x, const signed char* signs, void* out, int rows, int stride, const __nv_bfloat16* bias, cudaStream_t stream) {
    float alpha = 1.0f / sqrtf(W);
    using Input = std::conditional_t<Pre, float, __nv_bfloat16>;
    using Output = std::conditional_t<Pre, __nv_bfloat16, float>;
    transform<W, B, Input, Output, Pre><<<rows, B, 0, stream>>>(
        static_cast<const Input*>(x), signs, static_cast<Output*>(out), alpha, stride, bias);
}

template<bool Pre>
void dispatch_mixed(const void* x, const signed char* signs, void* out, int rows, int width, int stride, const __nv_bfloat16* bias, cudaStream_t stream) {
    switch (width) {
        case 1024: launch_mixed<1024, 32, Pre>(x, signs, out, rows, stride, bias, stream); break;
        case 2048: launch_mixed<2048, 64, Pre>(x, signs, out, rows, stride, bias, stream); break;
        case 4096: launch_mixed<4096, 128, Pre>(x, signs, out, rows, stride, bias, stream); break;
    }
}

void launch_w2_mixed(const void* x, const signed char* signs, void* out, int rows, int width,
                     bool pre, int stride, const void* bias, cudaStream_t stream) {
    if (pre) dispatch_mixed<true>(x, signs, out, rows, width, stride, static_cast<const __nv_bfloat16*>(bias), stream);
    else dispatch_mixed<false>(x, signs, out, rows, width, stride, static_cast<const __nv_bfloat16*>(bias), stream);
}
