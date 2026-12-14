#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

template<int W, class T>
__global__ void mx_fht(const uint8_t* bytes, const uint8_t* scales,
                       const int8_t* signs, T* output) {
    constexpr int chunks = W / 32;
    constexpr float levels[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    int lane = threadIdx.x;
    int row = blockIdx.x;
    float values[chunks];
    #pragma unroll
    for (int c = 0; c < chunks; ++c) {
        const int col = c * 32 + lane;
        unsigned packed = bytes[row * (W / 2) + col / 2];
        unsigned code = (packed >> (4 * (lane & 1))) & 15;
        float scale = lane == 0 ? ldexpf(1.f, int(scales[row * chunks + c])-127)*(1.f/3.f) : 0.f;
        scale = __shfl_sync(0xffffffff, scale, 0);
        float decoded = copysignf(levels[code & 7], (code & 8) ? -1.f : 1.f) * scale;
        values[c] = float(T(decoded)) * signs[col];
    }
    #pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
        #pragma unroll
        for (int c = 0; c < chunks; ++c) {
            float a = values[c], b = __shfl_xor_sync(0xffffffff, a, bit);
            values[c] = (lane & bit) ? b - a : a + b;
        }
    }
    #pragma unroll
    for (int bit = 1; bit < chunks; bit <<= 1) {
        #pragma unroll
        for (int c = 0; c < chunks; ++c) {
            if (!(c & bit)) {
                float a = values[c], b = values[c ^ bit];
                values[c] = a + b;
                values[c ^ bit] = a - b;
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < chunks; ++c)
        output[row * W + c * 32 + lane] = T(values[c] * (1.f / sqrtf(float(W))));
}

template<class T>
void launch(const at::Tensor& a, const at::Tensor& s, const at::Tensor& signs, at::Tensor& out) {
    auto stream = at::cuda::getCurrentCUDAStream();
#define CASE(W) case W: mx_fht<W,T><<<a.size(0),32,0,stream>>>(a.data_ptr<uint8_t>(),s.data_ptr<uint8_t>(),signs.data_ptr<int8_t>(),reinterpret_cast<T*>(out.data_ptr())); break
    switch (signs.numel()) { CASE(1024); CASE(4096); default: TORCH_CHECK(false, "unsupported width"); }
#undef CASE
}

at::Tensor transform(const at::Tensor& a, const at::Tensor& s, const at::Tensor& signs, bool bf16) {
    TORCH_CHECK(a.is_cuda() && s.device() == a.device() && signs.device() == a.device());
    TORCH_CHECK(a.is_contiguous() && s.is_contiguous() && signs.is_contiguous());
    auto w = signs.numel();
    TORCH_CHECK(a.dim() == 2 && s.dim() == 2 && a.size(1)*2 == w && s.size(1)*32 == w && s.size(0) >= a.size(0));
    auto out = at::empty({a.size(0), w}, a.options().dtype(bf16 ? at::kBFloat16 : at::kFloat));
    if (a.size(0)) {
        if (bf16) launch<__nv_bfloat16>(a,s,signs,out); else launch<float>(a,s,signs,out);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}
