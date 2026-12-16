#include <torch/extension.h>

namespace turbollm {

torch::Tensor rms_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    double eps,
    bool unit_offset);

torch::Tensor int4_gemv_cuda(
    torch::Tensor x,
    torch::Tensor qweight,
    torch::Tensor scales,
    c10::optional<torch::Tensor> bias,
    int group_size);

}  // namespace turbollm

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rms_norm", &turbollm::rms_norm_cuda, "Fused FP16 RMSNorm (CUDA)");
  m.def("int4_gemv", &turbollm::int4_gemv_cuda, "Fused INT4 GEMV (CUDA)");
}
