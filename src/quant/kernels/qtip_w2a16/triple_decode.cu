#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

template <typename T> __device__ T convert(float value);
template <> __device__ float convert(float value) {return value;}
template <> __device__ __half convert(float value) {return __float2half_rn(value);}
template <> __device__ __nv_bfloat16 convert(float value) {return __float2bfloat16_rn(value);}

struct Partition {
    const uint16_t* code;
    float scale;
};

template <typename T>
__global__ void decode(const Partition p0,const Partition p1,const Partition p2,
                       const float* __restrict__ lut,T* __restrict__ output) {
    constexpr int width=1024;
    const int partition=blockIdx.y;
    const Partition p=partition==0?p0:partition==1?p1:p2;
    const int idx=blockIdx.x*blockDim.x+threadIdx.x;
    const int tile=idx/128,pair=idx%128;
    const uint16_t* code=p.code+tile*32;
    const int word=pair/4,shift=(pair%4)*4;
    uint32_t packed=(uint32_t(code[word])<<16)|code[(word+1)%32];
    uint32_t state=(packed>>(16-shift))&65535u;
    uint32_t hash=state*(state+1);
    int entry=(hash>>6)&511;
    float sign=(hash&32768u)?-1.f:1.f;
    const int row=tile/64*16+pair/8;
    const int col=tile%64*16+pair%8*2;
    const int offset=(partition*width+row)*width+col;
    output[offset]=convert<T>(sign*lut[entry*2]*p.scale);
    output[offset+1]=convert<T>(lut[entry*2+1]*p.scale);
}
void launch_dec3(const void* a,const void* b,const void* c,const float* lut,
                float as,float bs,float cs,void* y,int dtype,cudaStream_t stream) {
    const Partition p0{(const uint16_t*)a,as},p1{(const uint16_t*)b,bs},p2{(const uint16_t*)c,cs};
    dim3 grid(2048,3);
    if(dtype==0) decode<<<grid,256,0,stream>>>(p0,p1,p2,lut,(float*)y);
    else if(dtype==1) decode<<<grid,256,0,stream>>>(p0,p1,p2,lut,(__nv_bfloat16*)y);
    else decode<<<grid,256,0,stream>>>(p0,p1,p2,lut,(__half*)y);
}
