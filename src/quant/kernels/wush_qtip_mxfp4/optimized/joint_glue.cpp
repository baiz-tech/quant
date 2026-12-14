#include <torch/extension.h>

namespace QUTLASS {
std::tuple<at::Tensor,at::Tensor> fusedQuantizeWushMxAbsMax(const at::Tensor&,const at::Tensor&,
                                                            at::Tensor&,at::Tensor&);
}
at::Tensor transform(const at::Tensor&,const at::Tensor&,const at::Tensor&,bool);
at::Tensor fused_launch(const at::Tensor&,const at::Tensor&,const at::Tensor&,int,int);
at::Tensor decode_both(const at::Tensor&,const at::Tensor&,int,int,int);
at::Tensor rotate_triplet(const at::Tensor&,const at::Tensor&,const at::Tensor&,bool);
at::Tensor combine(const at::Tensor&,const at::Tensor&,const std::optional<at::Tensor>&,int64_t);
at::Tensor decode3(at::Tensor,at::Tensor,at::Tensor,at::Tensor,float,float,float,c10::ScalarType);

class JointRunner {
public:
    JointRunner(at::Tensor wush,std::optional<at::Tensor> bias,std::vector<at::Tensor> codes,
                std::vector<at::Tensor> luts, std::vector<at::Tensor> su, at::Tensor sv,
                at::Tensor orig_lut, std::vector<double> orig_scales, int64_t n,
                int64_t preferred_m, std::vector<int> variants, bool bmm)
      : wush_(std::move(wush)),bias_(std::move(bias)),codes_(std::move(codes)),luts_(std::move(luts)),
        su_(std::move(su)),sv_(std::move(sv)),orig_lut_(std::move(orig_lut)),
        orig_scales_(std::move(orig_scales)),n_(n),preferred_m_(preferred_m),
        variants_(std::move(variants)),bmm_(bmm) {
        TORCH_CHECK(codes_.size()==1 || codes_.size()==3);
        if (codes_.size()==3) joined_su_=at::cat(su_,0);
    }

    at::Tensor operator()(const at::Tensor& value) {
        int64_t k=wush_.size(1);
        auto shape=value.sizes().vec();
        TORCH_CHECK(value.scalar_type()==at::kBFloat16 && shape.back()==k);
        shape.back()=n_*codes_.size();
        if (!value.numel()) return value.new_empty(shape);
        auto a=value.reshape({-1,k}).contiguous();
        auto m=a.size(0);
        auto q=a.new_empty({m,k/2},a.options().dtype(at::kByte));
        auto s=a.new_empty({(m+127)/128*128,k/32},a.options().dtype(at::kFloat8_e8m0fnu));
        QUTLASS::fusedQuantizeWushMxAbsMax(a,wush_,q,s);
        auto scale_bytes=s.view(at::kByte);
        at::Tensor y;
        if (codes_.size()==3) {
            auto x=rotate_triplet(q,scale_bytes,joined_su_,true);
            if (bmm_) {
                auto w=decode3(codes_[0],codes_[1],codes_[2],orig_lut_,
                               orig_scales_[0],orig_scales_[1],orig_scales_[2],at::kBFloat16);
                y=at::bmm(x,w.transpose(1,2));
            } else {
                y=a.new_empty({3,m,n_});
                for (int p=0;p<3;++p) {
                    int opcode=m==preferred_m_?variants_[p]:0;
                    auto w=decode_both(codes_[p],luts_[p],n_,k,opcode);
                    auto out=y[p];
                    at::mm_out(out,x[p],(opcode==1 || opcode==2)?w:w.t());
                }
            }
        } else {
            auto rotated=transform(q,scale_bytes,su_[0],true);
            auto op=m==preferred_m_?variants_[0]:0;
            y=fused_launch(rotated,codes_[0],luts_[0],n_,op).unsqueeze(0);
        }
        auto cfg=n_==4096 ? 256 : m<512 ? 64 : codes_.size()==3 ? 2 : 1;
        return combine(y,sv_,bias_,cfg).reshape(shape);
    }
private:
    at::Tensor wush_;
    std::optional<at::Tensor> bias_;
    std::vector<at::Tensor> codes_,luts_,su_;
    at::Tensor sv_,orig_lut_,joined_su_;
    std::vector<double> orig_scales_;
    int64_t n_,preferred_m_;
    std::vector<int> variants_;
    bool bmm_;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    pybind11::class_<JointRunner>(m,"Runner")
      .def(pybind11::init<at::Tensor,std::optional<at::Tensor>,std::vector<at::Tensor>,
           std::vector<at::Tensor>,std::vector<at::Tensor>,at::Tensor,at::Tensor,
           std::vector<double>,int64_t,int64_t,std::vector<int>,bool>())
      .def("__call__",&JointRunner::operator());
}
