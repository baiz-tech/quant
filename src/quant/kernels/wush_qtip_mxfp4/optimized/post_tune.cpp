#include <torch/extension.h>
#include <pybind11/stl.h>

at::Tensor combine(const at::Tensor&,const at::Tensor&,const std::optional<at::Tensor>&,int64_t);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("combine", &combine);
}
