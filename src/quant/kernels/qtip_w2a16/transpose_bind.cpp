#include <torch/extension.h>
at::Tensor decode_both(const at::Tensor&,const at::Tensor&,int,int,int);
at::Tensor fused_launch(const at::Tensor&,const at::Tensor&,const at::Tensor&,int,int);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("decode",&decode_both);
    m.def("linear",&fused_launch);
}
