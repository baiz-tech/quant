#include <torch/extension.h>
void pack_into(at::Tensor,at::Tensor,const at::Tensor&,const at::Tensor&,int);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("pack_into",&pack_into);}
