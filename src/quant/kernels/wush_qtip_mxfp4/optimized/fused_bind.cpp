#include <torch/extension.h>
at::Tensor transform(const at::Tensor&, const at::Tensor&, const at::Tensor&, bool);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) { m.def("transform",&transform); }
