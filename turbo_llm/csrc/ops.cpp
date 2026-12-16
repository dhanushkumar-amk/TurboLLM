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

torch::Tensor rope_cuda(
    torch::Tensor x,
    torch::Tensor cos_half,
    torch::Tensor sin_half);

torch::Tensor paged_attention_cuda(
    torch::Tensor query,
    torch::Tensor key_blocks,
    torch::Tensor value_blocks,
    torch::Tensor block_table,
    torch::Tensor seq_lengths,
    c10::optional<torch::Tensor> current_k,
    c10::optional<torch::Tensor> current_v);

}  // namespace turbollm

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rms_norm", &turbollm::rms_norm_cuda, "Fused FP16 RMSNorm (CUDA)");
  m.def("int4_gemv", &turbollm::int4_gemv_cuda, "Fused INT4 GEMV (CUDA)");
  m.def("rope", &turbollm::rope_cuda, "Fused FP16 RoPE (CUDA)");
  m.def("paged_attention", &turbollm::paged_attention_cuda, "Zero-gather Paged Attention (CUDA)");
}
