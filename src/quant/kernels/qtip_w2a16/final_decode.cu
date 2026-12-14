#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

__device__ __forceinline__ uint32_t unpack_pair(const uint16_t* c, const uint32_t* lut, int i) {
    int j = i >> 2;
    uint32_t packed = (uint32_t(c[j]) << 16) | uint32_t(c[(j+1)&31]);
    uint32_t state = (packed >> (16-((i&3)*4))) & 65535u;
    uint32_t h = state * (state+1);
    return lut[(h>>6)&511] ^ (h&32768u);
}

template<int N,int K,bool Transposed,int Threads>
__global__ void expand_kernel(const uint16_t* codes, const uint32_t* lut, uint32_t* out) {
    auto i = int(blockIdx.x * Threads + threadIdx.x);
    if constexpr(Transposed) {
        if (i >= N * K / 4) return;
        int n = (i % (N / 2)) * 2;
        int k = (i / (N / 2)) * 2;
        const auto c = codes + ((n/16)*(K/16)+(k/16))*32;
        int curr = (n%16)*8+(k%16)/2;
        auto a = unpack_pair(c,lut,curr);
        auto b = unpack_pair(c,lut,curr+8);
        auto o = k * (N / 2) + n / 2;
        out[o] = (a & 65535u) | (b << 16);
        out[o+N/2] = (a >> 16) | (b & 0xffff0000u);
    } else {
        if (i >= N * K / 2) return;
        int n = i / (K / 2), k = i % (K / 2);
        const auto c = codes + ((n/16)*(K/16)+(k/8))*32;
        out[i] = unpack_pair(c,lut,(n%16)*8+(k%8));
    }
}

template<int N,int K,int Warps>
__global__ void expand_warp(const uint16_t* codes, const uint32_t* lut, uint4* out) {
    int lane = threadIdx.x & 31;
    int tile = int(blockIdx.x) * Warps + threadIdx.x / 32;
    if (tile >= N * K / 256) return;
    auto word = uint32_t(codes[tile*32 + lane]);
    auto packed = (word << 16) | __shfl_sync(0xffffffffu, word, (lane+1)&31);
    uint4 values;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        auto state = (packed >> (16-j*4)) & 65535u;
        auto h = state*(state+1);
        reinterpret_cast<uint32_t*>(&values)[j] = lut[(h>>6)&511] ^ (h&32768u);
    }
    auto n = tile / (K/16) * 16 + lane / 2;
    auto k = tile % (K/16) * 2 + lane % 2;
    out[n * (K/8) + k] = values;
}

template<int N,int K>
void launch(const uint16_t* c,const uint32_t* l,uint32_t* o,int variant,cudaStream_t stream) {
    switch (variant) {
      case 0: expand_kernel<N,K,false,128><<<(N*K/2+127)/128,128,0,stream>>>(c,l,o); break;
      case 1: expand_kernel<N,K,true,128><<<(N*K/4+127)/128,128,0,stream>>>(c,l,o); break;
      case 2: expand_kernel<N,K,true,256><<<(N*K/4+255)/256,256,0,stream>>>(c,l,o); break;
      case 3: expand_warp<N,K,4><<<(N*K/256+3)/4,128,0,stream>>>(c,l,reinterpret_cast<uint4*>(o)); break;
      case 4: expand_warp<N,K,8><<<(N*K/256+7)/8,256,0,stream>>>(c,l,reinterpret_cast<uint4*>(o)); break;
      default: TORCH_CHECK(false,"bad variant");
    }
}

at::Tensor decode_both(const at::Tensor& codes,const at::Tensor& lut,int n,int k,int variant) {
    TORCH_CHECK(codes.is_cuda() && codes.is_contiguous() && codes.scalar_type()==at::kShort);
    TORCH_CHECK(lut.device()==codes.device() && lut.is_contiguous() && lut.scalar_type()==at::kInt);
    TORCH_CHECK(lut.numel()==512 && codes.numel()==int64_t(n)*k/8);
    c10::cuda::CUDAGuard guard(codes.device());
    auto options=codes.options().dtype(at::kBFloat16);
    auto out=(variant==0 || variant>=3)?at::empty({n,k},options):at::empty({k,n},options);
    auto stream=at::cuda::getCurrentCUDAStream();
    auto c=reinterpret_cast<const uint16_t*>(codes.data_ptr<int16_t>());
    auto l=reinterpret_cast<const uint32_t*>(lut.data_ptr<int32_t>());
    auto o=reinterpret_cast<uint32_t*>(out.data_ptr());
    if (n==1024 && k==1024) launch<1024,1024>(c,l,o,variant,stream);
    else if (n==4096 && k==1024) launch<4096,1024>(c,l,o,variant,stream);
    else if (n==1024 && k==4096) launch<1024,4096>(c,l,o,variant,stream);
    else TORCH_CHECK(false,"unsupported shape");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

at::Tensor fused_launch(const at::Tensor& input,const at::Tensor& codes,const at::Tensor& lut,int n,int variant) {
    TORCH_CHECK(input.is_contiguous() && input.device()==codes.device() &&
                input.scalar_type()==at::kBFloat16 && input.dim()==2);
    auto w = decode_both(codes,lut,n,input.size(1),variant);
    return at::mm(input, (variant==0 || variant>=3) ? w.t() : w);
}
