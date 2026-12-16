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

// Fused half-rotation RoPE kernel for (batch, heads, seq, head_dim).
__global__ void rope_fp16_kernel(
    const half* __restrict__ x,
    const float* __restrict__ cos_half,
    const float* __restrict__ sin_half,
    half* __restrict__ out,
    int heads,
    int seq_len,
    int head_dim) {
  const int row = blockIdx.x;
  const int b = row / (heads * seq_len);
  const int s = row % seq_len;
  const int half_dim = head_dim >> 1;
  const half* x_row = x + row * head_dim;
  half* out_row = out + row * head_dim;
  const float* cos_row = cos_half + (b * seq_len + s) * half_dim;
  const float* sin_row = sin_half + (b * seq_len + s) * half_dim;

  for (int i = threadIdx.x; i < half_dim; i += blockDim.x) {
    float x0 = __half2float(x_row[i]);
    float x1 = __half2float(x_row[i + half_dim]);
    float c = cos_row[i];
    float s_val = sin_row[i];
    out_row[i] = __float2half(x0 * c - x1 * s_val);
    out_row[i + half_dim] = __float2half(x1 * c + x0 * s_val);
  }
}

// Zero-gather online-softmax paged attention kernel for decode (1 block per (batch, q_head)).
__global__ void paged_attention_fp16_kernel(
    const half* __restrict__ query,
    const half* __restrict__ key_blocks,
    const half* __restrict__ value_blocks,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lengths,
    const half* __restrict__ current_k,
    const half* __restrict__ current_v,
    half* __restrict__ out,
    int num_q_heads,
    int num_kv_heads,
    int block_size,
    int head_dim,
    int max_blocks,
    float scale) {
  const int idx = blockIdx.x;
  const int b = idx / num_q_heads;
  const int qh = idx % num_q_heads;
  const int kvh = qh / (num_q_heads / num_kv_heads);

  extern __shared__ float smem[];
  float* q_vec = smem;
  float* acc_vec = smem + head_dim;
  float* reduce_buf = smem + 2 * head_dim;

  const half* q_ptr = query + (b * num_q_heads + qh) * head_dim;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    q_vec[d] = __half2float(q_ptr[d]);
    acc_vec[d] = 0.0f;
  }
  __syncthreads();

  float running_max = -1e30f;
  float running_sum = 0.0f;
  const int total_seq = seq_lengths[b];
  const int num_used_blocks = (total_seq + block_size - 1) / block_size;
  const int32_t* btable = block_table + b * max_blocks;

  for (int blk_i = 0; blk_i < num_used_blocks; ++blk_i) {
    const int phys = btable[blk_i];
    const int rem = total_seq - blk_i * block_size;
    const int valid = rem < block_size ? rem : block_size;
    const half* k_blk = key_blocks + ((phys * num_kv_heads + kvh) * block_size) * head_dim;
    const half* v_blk = value_blocks + ((phys * num_kv_heads + kvh) * block_size) * head_dim;

    for (int t = 0; t < valid; ++t) {
      const half* k_tok = k_blk + t * head_dim;
      const half* v_tok = v_blk + t * head_dim;
      float partial = 0.0f;
      for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        partial += q_vec[d] * __half2float(k_tok[d]);
      }
      float dot = block_reduce_sum(partial, reduce_buf) * scale;
      __shared__ float shared_prev_scale;
      __shared__ float shared_cur_weight;
      if (threadIdx.x == 0) {
        float new_max = fmaxf(running_max, dot);
        shared_prev_scale = expf(running_max - new_max);
        shared_cur_weight = expf(dot - new_max);
        running_sum = running_sum * shared_prev_scale + shared_cur_weight;
        running_max = new_max;
      }
      __syncthreads();
      for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        acc_vec[d] = acc_vec[d] * shared_prev_scale + shared_cur_weight * __half2float(v_tok[d]);
      }
      __syncthreads();
    }
  }

  if (current_k != nullptr && current_v != nullptr) {
    const half* ck_tok = current_k + (b * num_kv_heads + kvh) * head_dim;
    const half* cv_tok = current_v + (b * num_kv_heads + kvh) * head_dim;
    float partial = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      partial += q_vec[d] * __half2float(ck_tok[d]);
    }
    float dot = block_reduce_sum(partial, reduce_buf) * scale;
    __shared__ float shared_prev_scale;
    __shared__ float shared_cur_weight;
    if (threadIdx.x == 0) {
      float new_max = fmaxf(running_max, dot);
      shared_prev_scale = expf(running_max - new_max);
      shared_cur_weight = expf(dot - new_max);
      running_sum = running_sum * shared_prev_scale + shared_cur_weight;
      running_max = new_max;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
      acc_vec[d] = acc_vec[d] * shared_prev_scale + shared_cur_weight * __half2float(cv_tok[d]);
    }
    __syncthreads();
  }

  __shared__ float inv_sum;
  if (threadIdx.x == 0) {
    inv_sum = 1.0f / fmaxf(running_sum, 1e-12f);
  }
  __syncthreads();

  half* out_ptr = out + (b * num_q_heads + qh) * head_dim;
  for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
    out_ptr[d] = __float2half(acc_vec[d] * inv_sum);
  }
}

torch::Tensor rope_cuda(
    torch::Tensor x,
    torch::Tensor cos_half,
    torch::Tensor sin_half) {
  auto x_contig = x.contiguous();
  auto out = torch.empty_like(x_contig);
  const int batch = static_cast<int>(x_contig.size(0));
  const int heads = static_cast<int>(x_contig.size(1));
  const int seq_len = static_cast<int>(x_contig.size(2));
  const int head_dim = static_cast<int>(x_contig.size(3));
  const int rows = batch * heads * seq_len;
  const int threads = 64;
  rope_fp16_kernel<<<rows, threads>>>(
      reinterpret_cast<const half*>(x_contig.data_ptr<at::Half>()),
      cos_half.contiguous().data_ptr<float>(),
      sin_half.contiguous().data_ptr<float>(),
      reinterpret_cast<half*>(out.data_ptr<at::Half>()),
      heads,
      seq_len,
      head_dim);
  return out;
}

torch::Tensor paged_attention_cuda(
    torch::Tensor query,
    torch::Tensor key_blocks,
    torch::Tensor value_blocks,
    torch::Tensor block_table,
    torch::Tensor seq_lengths,
    c10::optional<torch::Tensor> current_k,
    c10::optional<torch::Tensor> current_v) {
  auto q_contig = query.contiguous();
  const int batch = static_cast<int>(q_contig.size(0));
  const int num_q_heads = static_cast<int>(q_contig.size(1));
  const int head_dim = static_cast<int>(q_contig.size(3));
  const int num_kv_heads = static_cast<int>(key_blocks.size(1));
  const int block_size = static_cast<int>(key_blocks.size(2));
  const int max_blocks = static_cast<int>(block_table.size(1));

  auto out = torch.empty({batch, 1, num_q_heads, head_dim}, q_contig.options());
  const half* ck_ptr = current_k.has_value()
      ? reinterpret_cast<const half*>(current_k.value().contiguous().data_ptr<at::Half>())
      : nullptr;
  const half* cv_ptr = current_v.has_value()
      ? reinterpret_cast<const half*>(current_v.value().contiguous().data_ptr<at::Half>())
      : nullptr;
  const int threads = 64;
  const size_t smem_bytes = static_cast<size_t>(2 * head_dim + 32) * sizeof(float);
  const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
  paged_attention_fp16_kernel<<<batch * num_q_heads, threads, smem_bytes>>>(
      reinterpret_cast<const half*>(q_contig.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(key_blocks.contiguous().data_ptr<at::Half>()),
      reinterpret_cast<const half*>(value_blocks.contiguous().data_ptr<at::Half>()),
      block_table.contiguous().data_ptr<int32_t>(),
      seq_lengths.contiguous().data_ptr<int32_t>(),
      ck_ptr,
      cv_ptr,
      reinterpret_cast<half*>(out.data_ptr<at::Half>()),
      num_q_heads,
      num_kv_heads,
      block_size,
      head_dim,
      max_blocks,
      scale);
  return out;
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
