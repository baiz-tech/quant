#include <torch/extension.h>

at::Tensor unpack(const at::Tensor&, const at::Tensor&);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("unpack", &unpack);
}
