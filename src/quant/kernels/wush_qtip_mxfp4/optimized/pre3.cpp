#include <torch/extension.h>
at::Tensor rotate_triplet(const at::Tensor&,const at::Tensor&,const at::Tensor&,bool);

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("rotate_triplet", &rotate_triplet);
}
