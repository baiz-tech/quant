/*
 * Copyright (C) 2025 Roberto L. Castro (Roberto.LopezCastro@ist.ac.at). All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <ATen/ATen.h>
#include <torch/types.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#ifndef QUTLASS_DISABLE_PYBIND
#include <torch/extension.h>
#endif

#include <iostream>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"

#include "fused_quantize_host.h"
#include "cutlass_extensions/gemm/device/gemm_quant_wush.h"

namespace QUTLASS {

using ElementInputA     = cutlass::bfloat16_t;
using ElementInputB     = cutlass::bfloat16_t;
using ElementGemmOutput = cutlass::bfloat16_t; //TODO (later):
using ElementOutput     = cutlass::float_e2m1_t;
using ElementAuxOutput  = ElementOutput;

using ElementAccumulator     = float;
using ElementComputeEpilogue = float;

using LayoutInputA = cutlass::layout::RowMajor;
using LayoutInputB = cutlass::layout::RowMajor;
using LayoutOutput = cutlass::layout::RowMajor;

template <typename ShapeMMAThreadBlock, typename ShapeMMAWarp, typename InstructionShape, bool Quest=true, int RotationSize=32>
using Gemm_ =
    cutlass::gemm::device::GemmQuantWushMx< //FIXME:
        ElementInputA, LayoutInputA,
        ElementInputB, LayoutInputB,
        ElementGemmOutput, LayoutOutput,
        ElementOutput, LayoutOutput,
        ElementAccumulator,
        cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm80,
        ShapeMMAThreadBlock,
        ShapeMMAWarp,
        InstructionShape,
        Quest,
        RotationSize
    >;

template <typename Gemm>
struct GemmRunner {
  uint64_t seed;

  GemmRunner() { }

  bool run(
    torch::Tensor &out,
    torch::Tensor &out_sf,
    torch::Tensor const&x,
    torch::Tensor const&y,
    int32_t M, int32_t N, int32_t K,
    torch::Device device)
  {

    using GemmCoord = cutlass::gemm::GemmCoord;
    Gemm gemmOp;

    typename Gemm::Arguments arguments{
      {static_cast<GemmCoord::Index>(M),
       static_cast<GemmCoord::Index>(N),
       static_cast<GemmCoord::Index>(K)},
      {(cutlass::bfloat16_t *)x.data_ptr(), K},
      {(cutlass::bfloat16_t *)y.data_ptr(), N},
      {(cutlass::float_e2m1_t *)out.data_ptr(), N},
      {(cutlass::float_e2m1_t *)out.data_ptr(), N},
      {(cutlass::float_ue8m0_t *)out_sf.data_ptr(), M},
        cutlass::bfloat16_t(0) //TODO (later): float
    };

    const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device.index());

    CUTLASS_CHECK(gemmOp.initialize(arguments, nullptr, stream));

    CUTLASS_CHECK(gemmOp(arguments, nullptr, stream));

    return true;
  }

};


template <int Rows>
void execute_packer(at::Tensor& D,at::Tensor& D_sf,const at::Tensor& A,const at::Tensor& B) {
  using TileShape = cutlass::gemm::GemmShape<Rows,32,32>;
  using WarpShape = cutlass::gemm::GemmShape<32,32,32>;
  using MmaShape = cutlass::gemm::GemmShape<16,8,16>;
  GemmRunner<Gemm_<TileShape,WarpShape,MmaShape,false,32>> run_gemm;
  run_gemm.run(D,D_sf,A,B,A.size(0),B.size(1),32,A.device());
}
} // namespace QUTLASS

void pack_into(at::Tensor D,at::Tensor D_sf,const at::Tensor& A,const at::Tensor& B,int rows) {
  TORCH_CHECK(A.is_cuda() && A.device()==B.device() && A.device()==D.device() && A.device()==D_sf.device());
  TORCH_CHECK(A.is_contiguous() && B.is_contiguous() && D.is_contiguous() && D_sf.is_contiguous());
  TORCH_CHECK(A.scalar_type()==at::kBFloat16 && B.scalar_type()==at::kBFloat16);
  TORCH_CHECK(D.scalar_type()==at::kByte && D_sf.scalar_type()==at::kFloat8_e8m0fnu);
  TORCH_CHECK(A.dim()==2 && B.dim()==2 && B.size(0)==32 && B.size(1)==A.size(1) && A.size(1)%32==0);
  TORCH_CHECK(D.sizes()==at::IntArrayRef({A.size(0),A.size(1)/2}));
  TORCH_CHECK(D_sf.dim()==2 && D_sf.size(0)>=A.size(0) && D_sf.size(1)==A.size(1)/32);
  if (A.size(0)==0) return;
  if (rows==32) QUTLASS::execute_packer<32>(D,D_sf,A,B);
  else if (rows==64) QUTLASS::execute_packer<64>(D,D_sf,A,B);
  else if (rows==128) QUTLASS::execute_packer<128>(D,D_sf,A,B);
  else TORCH_CHECK(false,"unsupported row tile");
}
