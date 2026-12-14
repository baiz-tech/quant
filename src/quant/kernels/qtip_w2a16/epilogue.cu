#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

template <int width, int threads, typename T, bool pre>
__global__ void transform(const T* __restrict__ x, const signed char* __restrict__ signs,
                          T* __restrict__ out, float scale,const T* __restrict__ bias) {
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
       T cast=static_cast<T>(pre ? v : v*signs[i]);
       if constexpr (!pre) if (bias) cast=static_cast<T>(float(cast)+float(bias[i]));
       out[row*width+i]=cast;
    }
}

template <int W, int B, typename T>
void launch(const void* x,const signed char* s,void* y,int rows,bool pre,const void* bias,cudaStream_t stream) {
    float alpha=1.0f/sqrtf(W);
    if(pre) transform<W,B,T,true><<<rows,B,0,stream>>>((const T*)x,s,(T*)y,alpha,(const T*)bias);
    else transform<W,B,T,false><<<rows,B,0,stream>>>((const T*)x,s,(T*)y,alpha,(const T*)bias);
}
template <typename T>
void dispatch(const void* x,const signed char* s,void* y,int rows,int width,int threads,bool pre,const void* bias,cudaStream_t stream) {
#define WIDTH(W) case W: if(threads==32) launch<W,32,T>(x,s,y,rows,pre,bias,stream); else if(threads==64) launch<W,64,T>(x,s,y,rows,pre,bias,stream); else launch<W,128,T>(x,s,y,rows,pre,bias,stream); break
    switch(width) { WIDTH(1024);WIDTH(2048);WIDTH(4096); }
#undef WIDTH
}
void launch_yaqa_epi(const void* x,const signed char* s,void* y,int rows,int width,int threads,int dtype,bool pre,const void* bias,cudaStream_t stream) {
    if(dtype==0) dispatch<float>(x,s,y,rows,width,threads,pre,bias,stream);
    else if(dtype==1) dispatch<__nv_bfloat16>(x,s,y,rows,width,threads,pre,bias,stream);
    else dispatch<__half>(x,s,y,rows,width,threads,pre,bias,stream);
}
