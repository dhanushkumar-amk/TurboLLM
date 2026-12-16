#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

namespace turbollm {

__inline__ __device__ float warp_reduce_sum(float val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffff, val, offset);
  }
  return val;
}

__inline__ __device__ float block_reduce_sum(float val, float* shared) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  val = warp_reduce_sum(val);
  if (lane == 0) {
    shared[wid] = val;
  }
  __syncthreads();
  val = (threadIdx.x < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
  if (wid == 0) {
    val = warp_reduce_sum(val);
  }
  return val;
}

// Fused FP16 RMSNorm with FP32 variance accumulation and optional +1 unit offset (Gemma).
__global__ void rms_norm_fp16_kernel(
    const half* __restrict__ x,
    const half* __restrict__ weight,
    half* __restrict__ out,
    int hidden_size,
    float eps,
    bool unit_offset) {
  __shared__ float shared[32];
  const int row = blockIdx.x;
  const half* x_row = x + row * hidden_size;
  half* out_row = out + row * hidden_size;

  float sq_sum = 0.0f;
  for (int idx = threadIdx.x; idx < hidden_size; idx += blockDim.x) {
    float v = __half2float(x_row[idx]);
    sq_sum += v * v;
  }
  sq_sum = block_reduce_sum(sq_sum, shared);

  __shared__ float inv_rms;
  if (threadIdx.x == 0) {
    inv_rms = rsqrtf(sq_sum / static_cast<float>(hidden_size) + eps);
  }
  __syncthreads();

  for (int idx = threadIdx.x; idx < hidden_size; idx += blockDim.x) {
    float v = __half2float(x_row[idx]);
    float w = __half2float(weight[idx]) + (unit_offset ? 1.0f : 0.0f);
    out_row[idx] = __float2half(v * inv_rms * w);
  }
}

// Fused packed-INT4 nibble unpack + group-scale dequantization + warp-reduced GEMV (batch=1 decode).
__global__ void int4_gemv_fp16_kernel(
    const half* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    const half* __restrict__ scales,
    const half* __restrict__ bias,
    half* __restrict__ out,
    int in_features,
    int out_features,
    int group_size) {
  const int row = blockIdx.x;
  if (row >= out_features) return;

  __shared__ float shared[32];
  const int packed_in = in_features >> 1;
  const int num_groups = in_features / group_size;
  const uint8_t* w_row = qweight + row * packed_in;
  const half* s_row = scales + row * num_groups;

  float acc = 0.0f;
  for (int p = threadIdx.x; p < packed_in; p += blockDim.x) {
    uint8_t byte_val = w_row[p];
    int q0 = static_cast<int>(byte_val & 0x0F) - 8;
    int q1 = static_cast<int>((byte_val >> 4) & 0x0F) - 8;

    int col0 = p << 1;
    int col1 = col0 + 1;
    float s0 = __half2float(s_row[col0 / group_size]);
    float s1 = __half2float(s_row[col1 / group_size]);

    float x0 = __half2float(x[col0]);
    float x1 = __half2float(x[col1]);
    acc += x0 * (static_cast<float>(q0) * s0) + x1 * (static_cast<float>(q1) * s1);
  }

  acc = block_reduce_sum(acc, shared);
  if (threadIdx.x == 0) {
    if (bias != nullptr) {
      acc += __half2float(bias[row]);
    }
    out[row] = __float2half(acc);
  }
}

// Fused half-rotation RoPE kernel for (batch * heads * seq, head_dim).
__global__ void rope_fp16_kernel(
    const half* __restrict__ x,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    half* __restrict__ out,
    int head_dim) {
  const int row = blockIdx.x;
  const int half_dim = head_dim >> 1;
  const half* x_row = x + row * head_dim;
  half* out_row = out + row * head_dim;
  const float* cos_row = cos_table + row * half_dim;
  const float* sin_row = sin_table + row * half_dim;

  for (int i = threadIdx.x; i < half_dim; i += blockDim.x) {
    float x0 = __half2float(x_row[i]);
    float x1 = __half2float(x_row[i + half_dim]);
    float c = cos_row[i];
    float s = sin_row[i];
    out_row[i] = __float2half(x0 * c - x1 * s);
    out_row[i + half_dim] = __float2half(x1 * c + x0 * s);
  }
}

torch::Tensor rms_norm_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    double eps,
    bool unit_offset) {
  auto x_2d = x.contiguous().view({-1, x.size(-1)});
  auto out = torch.empty_like(x_2d);
  const int rows = static_cast<int>(x_2d.size(0));
  const int hidden = static_cast<int>(x_2d.size(1));
  const int threads = 256;
  rms_norm_fp16_kernel<<<rows, threads>>>(
      reinterpret_cast<const half*>(x_2d.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(weight.contiguous().data_ptr<at::Half>()),
      reinterpret_cast<half*>(out.data_ptr<at::Half>()),
      hidden,
      static_cast<float>(eps),
      unit_offset);
  return out.view(x.sizes());
}

torch::Tensor int4_gemv_cuda(
    torch::Tensor x,
    torch::Tensor qweight,
    torch::Tensor scales,
    c10::optional<torch::Tensor> bias,
    int group_size) {
  auto x_flat = x.contiguous().view({-1});
  const int in_features = static_cast<int>(x_flat.size(0));
  const int out_features = static_cast<int>(qweight.size(0));
  auto out = torch.empty({out_features}, x.options());
  const half* bias_ptr = bias.has_value()
      ? reinterpret_cast<const half*>(bias.value().contiguous().data_ptr<at::Half>())
      : nullptr;
  const int threads = 128;
  int4_gemv_fp16_kernel<<<out_features, threads>>>(
      reinterpret_cast<const half*>(x_flat.data_ptr<at::Half>()),
      qweight.contiguous().data_ptr<uint8_t>(),
      reinterpret_cast<const half*>(scales.contiguous().data_ptr<at::Half>()),
      bias_ptr,
      reinterpret_cast<half*>(out.data_ptr<at::Half>()),
      in_features,
      out_features,
      group_size);
  auto out_sizes = x.sizes().vec();
  out_sizes.back() = out_features;
  return out.view(out_sizes);
}

}  // namespace turbollm
