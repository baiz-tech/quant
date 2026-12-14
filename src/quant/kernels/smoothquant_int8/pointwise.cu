#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

template<class T> __global__ void encode(const T* x, const float* smooth, int8_t* q, float* scales, int m, int k) {
  int row = blockIdx.x;
  int lane = threadIdx.x;
  if (row >= m) {
    for (int i=lane;i<k;i+=blockDim.x) q[row*k+i]=0;
    return;
  }
  float mx=0;
  for(int i=lane;i<k;i+=blockDim.x) mx=fmaxf(mx,fabsf(float(x[row*k+i])/smooth[i]));
  for(int d=16;d>0;d>>=1) mx=fmaxf(mx,__shfl_down_sync(0xffffffff,mx,d));
  __shared__ float partial[8], scale;
  if((lane&31)==0) partial[lane>>5]=mx;
  __syncthreads();
  if(lane==0){
    for(int j=1;j<8;++j) mx=fmaxf(mx,partial[j]);
    scale=mx*(1.0f/127.0f);
    if(scale==0) scale=1;
    scales[row]=scale;
  }
  __syncthreads();
  for(int i=lane;i<k;i+=blockDim.x){
    int v=__float2int_rn((float(x[row*k+i])/smooth[i])/scale);
    q[row*k+i]=max(-127,min(127,v));
  }
}

template <class Output, class Bias>
__global__ void decode(const int32_t* accum, const float* input_scale,
                       const float* weight_scale, const Bias* bias, Output* out,
                       int count, int n, bool cast_bias) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const int column = index % n;
  float value = float(accum[index]) * input_scale[index / n] * weight_scale[column];
  if (bias) {
    const float offset = float(bias[column]);
    value += cast_bias ? float(Output(offset)) : offset;
  }
  out[index] = Output(value);
}

template <class Output>
void launch_decode(const int32_t* accum, const float* input_scale,
                   const float* weight_scale, const void* bias, void* out,
                   int count, int n, int bias_type, bool cast_bias,
                   cudaStream_t stream) {
  const int grid = (count + 255) / 256;
  auto* output = static_cast<Output*>(out);
  if (bias_type == 0) {
    decode<<<grid, 256, 0, stream>>>(accum, input_scale, weight_scale,
        static_cast<const __half*>(bias), output, count, n, cast_bias);
  } else if (bias_type == 1) {
    decode<<<grid, 256, 0, stream>>>(accum, input_scale, weight_scale,
        static_cast<const __nv_bfloat16*>(bias), output, count, n, cast_bias);
  } else {
    decode<<<grid, 256, 0, stream>>>(accum, input_scale, weight_scale,
        static_cast<const float*>(bias), output, count, n, cast_bias);
  }
}

extern "C" int sq_encode(const void* x,const float* s,int8_t* q,float* d,int m,int k,int padded,int type,cudaStream_t stream){
  if(type==2) encode<<<padded,256,0,stream>>>((const float*)x,s,q,d,m,k);
  else if(type==1) encode<<<padded,256,0,stream>>>((const __nv_bfloat16*)x,s,q,d,m,k);
  else encode<<<padded,256,0,stream>>>((const __half*)x,s,q,d,m,k);
  return cudaGetLastError();
}
extern "C" int sq_decode(const int32_t* accum, const float* input_scale,
                         const float* weight_scale, const void* bias,
                         void* out, int m, int n, int output_type,
                         int bias_type, int cast_bias, cudaStream_t stream) {
  if (output_type == 0) {
    launch_decode<__half>(accum, input_scale, weight_scale, bias, out, m * n,
        n, bias_type, cast_bias, stream);
  } else if (output_type == 1) {
    launch_decode<__nv_bfloat16>(accum, input_scale, weight_scale, bias, out,
        m * n, n, bias_type, cast_bias, stream);
  } else {
    launch_decode<float>(accum, input_scale, weight_scale, bias, out, m * n,
        n, bias_type, cast_bias, stream);
  }
  return cudaGetLastError();
}
