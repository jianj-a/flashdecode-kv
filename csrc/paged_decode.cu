// Split-KV paged decode attention (flash-decoding style), v1 + v2 kernels.
//
// Grid:  (num_splits, num_kv_heads, batch). One CTA = one (seq, kv_head, split).
// Block: NUM_WARPS warps. Warps stride over the tokens of the split; each warp
//        keeps its own online-softmax state, then the CTA merges warps in smem.
//
// Key choices (see README "设计取舍"):
//  * GQA reuse: a CTA serves all GROUP query heads that share one kv head, so
//    each K/V vector is read from DRAM once instead of GROUP times.
//  * Online softmax in the log2 domain (q is pre-scaled by sm_scale*log2(e))
//    so the inner loop uses exp2f.
//  * Split-KV: when B*Hkv CTAs cannot fill the GPU, the sequence is cut into
//    partitions; each writes (o, lse) and combine_splits_kernel merges them.
//  * INT8 / FP8 KV: cache_t = int8_t or __nv_fp8_e4m3 plus a per-(token, head)
//    fp32 scale, dequantised in registers right after the load. Halves the DRAM
//    bytes of the cache. FP8 pairs are converted with the sm_89 e4m3x2 -> f16x2
//    instruction.
//
// Layouts:
//   q            [B, Hq, D]                 scalar_t (half / bf16)
//   k/v_cache    [NB, Hkv, BS, D]           cache_t  (scalar_t, int8 or fp8 e4m3)
//   k/v_scale    [NB, Hkv, BS]              float    (int8 / fp8 only)
//   block_tables [B, max_blocks_per_seq]    int32
//   seq_lens     [B]                        int32
//   part_o       [B, Hq, S, D] float,  part_lse [B, Hq, S] float (log2 domain)

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>

#include <cstdint>
#include <type_traits>

namespace flashdecode {

constexpr int kWarpSize = 32;
constexpr int kNumWarps = 4;
constexpr float kLog2e = 1.4426950408889634f;

struct DecodeParams {
  void* out;
  float* part_o;
  float* part_lse;
  const void* q;
  const void* k_cache;
  const void* v_cache;
  const float* k_scale;
  const float* v_scale;
  const int* block_tables;
  const int* seq_lens;
  int num_kv_heads;
  int block_size;
  int max_blocks_per_seq;
  // Element strides of the KV cache viewed as [num_blocks, Hkv, block_size, D]
  // (D contiguous). Lets the kernel read HND (ours) and NHD (vLLM / nano-vllm)
  // layouts without copying.
  int64_t kv_stride_block, kv_stride_head, kv_stride_tok;
  // Same for the int8 scale tensors viewed as [num_blocks, Hkv, block_size].
  int64_t sc_stride_block, sc_stride_head, sc_stride_tok;
  int partition_size;
  int num_splits;
  float scale_log2;  // sm_scale * log2(e)
};

// ---------------------------------------------------------------- type utils
template <typename T> __device__ __forceinline__ float to_float(T x);
template <> __device__ __forceinline__ float to_float<__half>(__half x) { return __half2float(x); }
template <> __device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }
template <> __device__ __forceinline__ float to_float<int8_t>(int8_t x) { return static_cast<float>(x); }
template <> __device__ __forceinline__ float to_float<__nv_fp8_e4m3>(__nv_fp8_e4m3 x) { return static_cast<float>(x); }

// 1-byte caches that carry a per-(token, head) scale.
template <typename T>
constexpr bool kIsQuantCache = std::is_same<T, int8_t>::value || std::is_same<T, __nv_fp8_e4m3>::value;

template <typename T> __device__ __forceinline__ T from_float(float x);
template <> __device__ __forceinline__ __half from_float<__half>(float x) { return __float2half(x); }
template <> __device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float x) { return __float2bfloat16(x); }

// N contiguous elements loaded with a single vector instruction.
template <typename T, int N>
struct alignas(sizeof(T) * N) Vec {
  T v[N];
};

template <typename T, int N>
__device__ __forceinline__ void vec_to_float(const Vec<T, N>& x, float* dst) {
#pragma unroll
  for (int i = 0; i < N; ++i) dst[i] = to_float<T>(x.v[i]);
}

// FP8: convert two elements per instruction (cvt.rn.f16x2.e4m3x2 on sm_89).
template <int N>
__device__ __forceinline__ void vec_to_float(const Vec<__nv_fp8_e4m3, N>& x, float* dst) {
  static_assert(N % 2 == 0, "fp8 vectors are converted in pairs");
  const __nv_fp8x2_storage_t* pairs = reinterpret_cast<const __nv_fp8x2_storage_t*>(x.v);
#pragma unroll
  for (int i = 0; i < N / 2; ++i) {
    const __half2 h = __half2(__nv_cvt_fp8x2_to_halfraw2(pairs[i], __NV_E4M3));
    const float2 f = __half22float2(h);
    dst[2 * i] = f.x;
    dst[2 * i + 1] = f.y;
  }
}

template <typename T, int N>
__device__ __forceinline__ void load_as_float(const T* ptr, float (&dst)[N]) {
  const Vec<T, N> x = *reinterpret_cast<const Vec<T, N>*>(ptr);
  vec_to_float(x, dst);
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int off = kWarpSize / 2; off > 0; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off);
  return x;
}

// Merge the per-warp softmax states in shared memory and write this CTA's
// result: directly to `out` when there is one split, else as (o, lse) partials.
template <typename scalar_t, int HEAD_DIM, int GROUP>
__device__ __forceinline__ void cta_merge_store(const DecodeParams& p, const float (&s_m)[kNumWarps][GROUP],
                                                const float (&s_l)[kNumWarps][GROUP],
                                                const float (&s_acc)[kNumWarps][GROUP][HEAD_DIM], int b, int kvh,
                                                int split) {
  const int num_q_heads = p.num_kv_heads * GROUP;
  for (int idx = threadIdx.x; idx < GROUP * HEAD_DIM; idx += blockDim.x) {
    const int g = idx / HEAD_DIM;
    const int d = idx % HEAD_DIM;
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < kNumWarps; ++w) M = fmaxf(M, s_m[w][g]);

    float L = 0.f, O = 0.f;
    if (M != -INFINITY) {
#pragma unroll
      for (int w = 0; w < kNumWarps; ++w) {
        const float c = exp2f(s_m[w][g] - M);  // 0 for empty warps (m = -inf)
        L += s_l[w][g] * c;
        O += s_acc[w][g][d] * c;
      }
    }
    const float o = L > 0.f ? O / L : 0.f;
    const size_t row = (size_t)b * num_q_heads + kvh * GROUP + g;

    if (p.num_splits == 1) {
      static_cast<scalar_t*>(p.out)[row * HEAD_DIM + d] = from_float<scalar_t>(o);
    } else {
      p.part_o[(row * p.num_splits + split) * HEAD_DIM + d] = o;
      if (d == 0) p.part_lse[row * p.num_splits + split] = L > 0.f ? M + __log2f(L) : -INFINITY;
    }
  }
}

// ------------------------------------------------------------ v1 kernel
template <typename scalar_t, typename cache_t, int HEAD_DIM, int GROUP>
__global__ void __launch_bounds__(kNumWarps * kWarpSize)
paged_decode_split_kernel_v1(const DecodeParams p) {
  constexpr int EPL = HEAD_DIM / kWarpSize;  // elements per lane
  constexpr bool kQuant = kIsQuantCache<cache_t>;

  const int split = blockIdx.x;
  const int kvh = blockIdx.y;
  const int b = blockIdx.z;
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int num_q_heads = p.num_kv_heads * GROUP;

  const int seq_len = p.seq_lens[b];
  const int start = split * p.partition_size;
  const int end = min(start + p.partition_size, seq_len);

  // q for every head in the GQA group, pre-scaled into the log2 domain.
  const scalar_t* q = static_cast<const scalar_t*>(p.q);
  float qr[GROUP][EPL];
#pragma unroll
  for (int g = 0; g < GROUP; ++g) {
    const int h = kvh * GROUP + g;
    load_as_float<scalar_t, EPL>(q + ((size_t)b * num_q_heads + h) * HEAD_DIM + lane * EPL, qr[g]);
#pragma unroll
    for (int i = 0; i < EPL; ++i) qr[g][i] *= p.scale_log2;
  }

  float m[GROUP], l[GROUP], acc[GROUP][EPL];
#pragma unroll
  for (int g = 0; g < GROUP; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.f;
#pragma unroll
    for (int i = 0; i < EPL; ++i) acc[g][i] = 0.f;
  }

  const cache_t* k_cache = static_cast<const cache_t*>(p.k_cache);
  const cache_t* v_cache = static_cast<const cache_t*>(p.v_cache);
  const int* bt = p.block_tables + (size_t)b * p.max_blocks_per_seq;

  for (int t = start + warp; t < end; t += kNumWarps) {
    const int phys = bt[t / p.block_size];
    const int off = t % p.block_size;
    const int64_t kv_off = phys * p.kv_stride_block + kvh * p.kv_stride_head + off * p.kv_stride_tok;
    const int64_t sc_off = phys * p.sc_stride_block + kvh * p.sc_stride_head + off * p.sc_stride_tok;
    const int64_t elem = kv_off + lane * EPL;

    float kf[EPL], vf[EPL];
    load_as_float<cache_t, EPL>(k_cache + elem, kf);
    load_as_float<cache_t, EPL>(v_cache + elem, vf);  // issued early to overlap with the reduction
    if constexpr (kQuant) {
      const float ks = p.k_scale[sc_off], vs = p.v_scale[sc_off];
#pragma unroll
      for (int i = 0; i < EPL; ++i) { kf[i] *= ks; vf[i] *= vs; }
    }

#pragma unroll
    for (int g = 0; g < GROUP; ++g) {
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < EPL; ++i) s += qr[g][i] * kf[i];
      s = warp_sum(s);  // every lane now holds the full score

      const float m_new = fmaxf(m[g], s);
      const float alpha = exp2f(m[g] - m_new);
      const float pr = exp2f(s - m_new);
      l[g] = l[g] * alpha + pr;
#pragma unroll
      for (int i = 0; i < EPL; ++i) acc[g][i] = acc[g][i] * alpha + pr * vf[i];
      m[g] = m_new;
    }
  }

  // ---- merge the warps of this CTA
  __shared__ float s_m[kNumWarps][GROUP];
  __shared__ float s_l[kNumWarps][GROUP];
  __shared__ float s_acc[kNumWarps][GROUP][HEAD_DIM];
#pragma unroll
  for (int g = 0; g < GROUP; ++g) {
    if (lane == 0) {
      s_m[warp][g] = m[g];
      s_l[warp][g] = l[g];
    }
#pragma unroll
    for (int i = 0; i < EPL; ++i) s_acc[warp][g][lane * EPL + i] = acc[g][i];
  }
  __syncthreads();
  cta_merge_store<scalar_t, HEAD_DIM, GROUP>(p, s_m, s_l, s_acc, b, kvh, split);
}

// ----------------------------------------------------------- v2 kernel
// v1's bottleneck (measured): every token costs GROUP full-warp reductions
// (5 shuffles each) and every lane loads only 8 B (fp16) / 4 B (int8) per
// tensor, so too few bytes are in flight to saturate DRAM.
//
// v2: a token is handled by a sub-group of TPT = HEAD_DIM / EPL lanes, so one
// warp processes TPW = 32 / TPT tokens per step.
//  * loads are 16 B per lane per instruction (EPL elements as NCHUNK chunks),
//  * a score needs log2(TPT) shuffles shared by TPW tokens,
//  * the TPW sub-group states are merged once at the end with a butterfly.
// Lane `sub` of a sub-group owns dims (j*TPT + sub)*CHUNK + i, j < NCHUNK, so
// for each load instruction the sub-group reads one contiguous TPT*16 B span.
template <typename cache_t, int EPL>
struct LaneMap {
  static constexpr int CHUNK = (EPL * sizeof(cache_t) > 16) ? int(16 / sizeof(cache_t)) : EPL;
  static constexpr int NCHUNK = EPL / CHUNK;
};

template <typename T, int N>
__device__ __forceinline__ void load_chunk(const T* ptr, float* dst) {
  const Vec<T, N> x = *reinterpret_cast<const Vec<T, N>*>(ptr);
  vec_to_float(x, dst);
}

template <typename scalar_t, typename cache_t, int HEAD_DIM, int GROUP, int EPL>
__global__ void __launch_bounds__(kNumWarps * kWarpSize)
paged_decode_split_kernel_v2(const DecodeParams p) {
  constexpr int TPT = HEAD_DIM / EPL;   // lanes per token
  constexpr int TPW = kWarpSize / TPT;  // tokens per warp step
  constexpr int CHUNK = LaneMap<cache_t, EPL>::CHUNK;
  constexpr int NCHUNK = LaneMap<cache_t, EPL>::NCHUNK;
  constexpr bool kQuant = kIsQuantCache<cache_t>;
  static_assert(TPT >= 1 && TPT <= kWarpSize && (TPT & (TPT - 1)) == 0, "TPT must be a power of 2");

  const int split = blockIdx.x;
  const int kvh = blockIdx.y;
  const int b = blockIdx.z;
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int sub = lane % TPT;
  const int tok = lane / TPT;
  const int num_q_heads = p.num_kv_heads * GROUP;

  const int seq_len = p.seq_lens[b];
  const int start = split * p.partition_size;
  const int end = min(start + p.partition_size, seq_len);

  const scalar_t* q = static_cast<const scalar_t*>(p.q);
  float qr[GROUP][EPL];
#pragma unroll
  for (int g = 0; g < GROUP; ++g) {
    const scalar_t* qp = q + ((size_t)b * num_q_heads + kvh * GROUP + g) * HEAD_DIM;
#pragma unroll
    for (int j = 0; j < NCHUNK; ++j) load_chunk<scalar_t, CHUNK>(qp + (j * TPT + sub) * CHUNK, &qr[g][j * CHUNK]);
#pragma unroll
    for (int i = 0; i < EPL; ++i) qr[g][i] *= p.scale_log2;
  }

  float m[GROUP], l[GROUP], acc[GROUP][EPL];
#pragma unroll
  for (int g = 0; g < GROUP; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.f;
#pragma unroll
    for (int i = 0; i < EPL; ++i) acc[g][i] = 0.f;
  }

  const cache_t* k_cache = static_cast<const cache_t*>(p.k_cache);
  const cache_t* v_cache = static_cast<const cache_t*>(p.v_cache);
  const int* bt = p.block_tables + (size_t)b * p.max_blocks_per_seq;
  constexpr int STEP = kNumWarps * TPW;

  // The loop bound is uniform per warp, so every lane reaches the shuffles.
  for (int t0 = start + warp * TPW; t0 < end; t0 += STEP) {
    const int t = t0 + tok;
    const bool valid = t < end;
    float kf[EPL], vf[EPL];
    if (valid) {
      const int phys = bt[t / p.block_size];
      const int off = t % p.block_size;
      const int64_t sc_off = phys * p.sc_stride_block + kvh * p.sc_stride_head + off * p.sc_stride_tok;
      const cache_t* kp = k_cache + phys * p.kv_stride_block + kvh * p.kv_stride_head + off * p.kv_stride_tok;
      const cache_t* vp = v_cache + phys * p.kv_stride_block + kvh * p.kv_stride_head + off * p.kv_stride_tok;
#pragma unroll
      for (int j = 0; j < NCHUNK; ++j) {
        load_chunk<cache_t, CHUNK>(kp + (j * TPT + sub) * CHUNK, &kf[j * CHUNK]);
        load_chunk<cache_t, CHUNK>(vp + (j * TPT + sub) * CHUNK, &vf[j * CHUNK]);
      }
      if constexpr (kQuant) {
        const float ks = p.k_scale[sc_off], vs = p.v_scale[sc_off];
#pragma unroll
        for (int i = 0; i < EPL; ++i) { kf[i] *= ks; vf[i] *= vs; }
      }
    } else {
#pragma unroll
      for (int i = 0; i < EPL; ++i) kf[i] = vf[i] = 0.f;
    }

#pragma unroll
    for (int g = 0; g < GROUP; ++g) {
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < EPL; ++i) s += qr[g][i] * kf[i];
#pragma unroll
      for (int off = TPT / 2; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);

      if (valid) {
        const float m_new = fmaxf(m[g], s);
        const float alpha = exp2f(m[g] - m_new);
        const float pr = exp2f(s - m_new);
        l[g] = l[g] * alpha + pr;
#pragma unroll
        for (int i = 0; i < EPL; ++i) acc[g][i] = acc[g][i] * alpha + pr * vf[i];
        m[g] = m_new;
      }
    }
  }

  // Butterfly-merge the TPW sub-group states; afterwards every lane holds the warp total.
#pragma unroll
  for (int off = TPT; off < kWarpSize; off <<= 1) {
#pragma unroll
    for (int g = 0; g < GROUP; ++g) {
      const float m_o = __shfl_xor_sync(0xffffffffu, m[g], off);
      const float l_o = __shfl_xor_sync(0xffffffffu, l[g], off);
      const float M = fmaxf(m[g], m_o);
      const float a = M == -INFINITY ? 0.f : exp2f(m[g] - M);
      const float c = M == -INFINITY ? 0.f : exp2f(m_o - M);
      l[g] = l[g] * a + l_o * c;
#pragma unroll
      for (int i = 0; i < EPL; ++i) {
        const float acc_o = __shfl_xor_sync(0xffffffffu, acc[g][i], off);
        acc[g][i] = acc[g][i] * a + acc_o * c;
      }
      m[g] = M;
    }
  }

  __shared__ float s_m[kNumWarps][GROUP];
  __shared__ float s_l[kNumWarps][GROUP];
  __shared__ float s_acc[kNumWarps][GROUP][HEAD_DIM];
  if (tok == 0) {
#pragma unroll
    for (int g = 0; g < GROUP; ++g) {
      if (sub == 0) {
        s_m[warp][g] = m[g];
        s_l[warp][g] = l[g];
      }
#pragma unroll
      for (int j = 0; j < NCHUNK; ++j)
#pragma unroll
        for (int i = 0; i < CHUNK; ++i) s_acc[warp][g][(j * TPT + sub) * CHUNK + i] = acc[g][j * CHUNK + i];
    }
  }
  __syncthreads();
  cta_merge_store<scalar_t, HEAD_DIM, GROUP>(p, s_m, s_l, s_acc, b, kvh, split);
}

// ---------------------------------------------------------- combine kernel
// Grid (Hq, B), block HEAD_DIM threads. Merges the per-split partial results.
template <typename scalar_t>
__global__ void combine_splits_kernel(scalar_t* __restrict__ out, const float* __restrict__ part_o,
                                      const float* __restrict__ part_lse, int num_splits, int head_dim) {
  const int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
  const size_t row = (size_t)b * gridDim.x + h;
  const float* lse = part_lse + row * num_splits;

  float M = -INFINITY;
  for (int s = 0; s < num_splits; ++s) M = fmaxf(M, lse[s]);

  float L = 0.f, O = 0.f;
  if (M != -INFINITY) {
    for (int s = 0; s < num_splits; ++s) {
      const float w = exp2f(lse[s] - M);
      L += w;
      O += w * part_o[(row * num_splits + s) * head_dim + d];
    }
  }
  out[row * head_dim + d] = from_float<scalar_t>(L > 0.f ? O / L : 0.f);
}

// ---------------------------------------------------------------- dispatch
struct KernelCfg {
  int version;  // 1 or 2
  int epl;      // v2 only: elements per lane (8 or 16)
};

template <typename scalar_t, typename cache_t, int HEAD_DIM, int GROUP>
void launch_split(const DecodeParams& p, int batch, KernelCfg cfg, cudaStream_t stream) {
  const dim3 grid(p.num_splits, p.num_kv_heads, batch);
  const int threads = kNumWarps * kWarpSize;
  if (cfg.version == 1) {
    paged_decode_split_kernel_v1<scalar_t, cache_t, HEAD_DIM, GROUP><<<grid, threads, 0, stream>>>(p);
  } else if (cfg.epl == 8) {
    paged_decode_split_kernel_v2<scalar_t, cache_t, HEAD_DIM, GROUP, 8><<<grid, threads, 0, stream>>>(p);
  } else if (cfg.epl == 16) {
    paged_decode_split_kernel_v2<scalar_t, cache_t, HEAD_DIM, GROUP, 16><<<grid, threads, 0, stream>>>(p);
  } else {
    TORCH_CHECK(false, "unsupported elems_per_lane ", cfg.epl, " (expected 8/16)");
  }
}

template <typename scalar_t, typename cache_t, int HEAD_DIM>
void dispatch_group(const DecodeParams& p, int batch, int group, KernelCfg cfg, cudaStream_t stream) {
  switch (group) {
    case 1: launch_split<scalar_t, cache_t, HEAD_DIM, 1>(p, batch, cfg, stream); break;
    case 2: launch_split<scalar_t, cache_t, HEAD_DIM, 2>(p, batch, cfg, stream); break;
    case 4: launch_split<scalar_t, cache_t, HEAD_DIM, 4>(p, batch, cfg, stream); break;
    case 8: launch_split<scalar_t, cache_t, HEAD_DIM, 8>(p, batch, cfg, stream); break;
    default: TORCH_CHECK(false, "unsupported GQA group size ", group, " (expected 1/2/4/8)");
  }
}

template <typename scalar_t, typename cache_t>
void dispatch_head_dim(const DecodeParams& p, int batch, int head_dim, int group, KernelCfg cfg,
                       cudaStream_t stream) {
  switch (head_dim) {
    case 64: dispatch_group<scalar_t, cache_t, 64>(p, batch, group, cfg, stream); break;
    case 128: dispatch_group<scalar_t, cache_t, 128>(p, batch, group, cfg, stream); break;
    default: TORCH_CHECK(false, "unsupported head_dim ", head_dim, " (expected 64/128)");
  }
}

enum class CacheKind { kNative, kInt8, kFp8 };

template <typename scalar_t>
void run(DecodeParams& p, CacheKind kind, int batch, int num_q_heads, int head_dim, int group, KernelCfg cfg,
         cudaStream_t stream) {
  if (kind == CacheKind::kInt8) {
    dispatch_head_dim<scalar_t, int8_t>(p, batch, head_dim, group, cfg, stream);
  } else if (kind == CacheKind::kFp8) {
    dispatch_head_dim<scalar_t, __nv_fp8_e4m3>(p, batch, head_dim, group, cfg, stream);
  } else {
    dispatch_head_dim<scalar_t, scalar_t>(p, batch, head_dim, group, cfg, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (p.num_splits > 1) {
    combine_splits_kernel<scalar_t><<<dim3(num_q_heads, batch), head_dim, 0, stream>>>(
        static_cast<scalar_t*>(p.out), p.part_o, p.part_lse, p.num_splits, head_dim);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

}  // namespace flashdecode

// --------------------------------------------------------------- host entry
torch::Tensor paged_decode_attention(
    torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    c10::optional<torch::Tensor> k_scale, c10::optional<torch::Tensor> v_scale,
    torch::Tensor block_tables, torch::Tensor seq_lens,
    double sm_scale, int64_t partition_size, int64_t num_splits, int64_t version, int64_t elems_per_lane) {
  using namespace flashdecode;

  TORCH_CHECK(q.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda(), "tensors must be on CUDA");
  TORCH_CHECK(q.dim() == 3 && k_cache.dim() == 4, "q [B,Hq,D], cache [NB,Hkv,BS,D]");
  TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
  TORCH_CHECK(k_cache.sizes() == v_cache.sizes() && k_cache.strides() == v_cache.strides() &&
                  k_cache.dtype() == v_cache.dtype(), "k/v cache mismatch");
  TORCH_CHECK(k_cache.stride(3) == 1, "cache head_dim must be contiguous");
  {
    // every per-token vector must start on a 16-byte boundary for the vector loads
    const int64_t esz = k_cache.element_size();
    for (int d = 0; d < 3; ++d)
      TORCH_CHECK((k_cache.stride(d) * esz) % 16 == 0, "cache strides must be multiples of 16 bytes");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(k_cache.data_ptr()) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(v_cache.data_ptr()) % 16 == 0, "cache must be 16-byte aligned");
  }
  TORCH_CHECK(block_tables.dtype() == torch::kInt32 && seq_lens.dtype() == torch::kInt32, "int32 tables expected");
  TORCH_CHECK(block_tables.is_contiguous() && seq_lens.is_contiguous(), "tables must be contiguous");
  TORCH_CHECK(num_splits >= 1 && partition_size >= 1, "bad split config");
  TORCH_CHECK(version == 1 || version == 2, "version must be 1 or 2");

  const int batch = q.size(0), num_q_heads = q.size(1), head_dim = q.size(2);
  const int num_kv_heads = k_cache.size(1), block_size = k_cache.size(2);
  TORCH_CHECK(k_cache.size(3) == head_dim, "head_dim mismatch");
  TORCH_CHECK(num_q_heads % num_kv_heads == 0, "Hq must be a multiple of Hkv");
  const int group = num_q_heads / num_kv_heads;

  const bool is_int8 = k_cache.scalar_type() == torch::kChar;
  const bool is_fp8 = k_cache.scalar_type() == torch::kFloat8_e4m3fn;
  const bool int8_cache = is_int8 || is_fp8;  // 1-byte cache with per-(token, head) scales
  const CacheKind kind = is_int8 ? CacheKind::kInt8 : (is_fp8 ? CacheKind::kFp8 : CacheKind::kNative);
  if (int8_cache) {
    TORCH_CHECK(k_scale.has_value() && v_scale.has_value(), "int8/fp8 cache needs k_scale and v_scale");
    TORCH_CHECK(k_scale->dtype() == torch::kFloat32 && v_scale->dtype() == torch::kFloat32, "scales must be fp32");
    TORCH_CHECK(k_scale->dim() == 3 && k_scale->size(0) == k_cache.size(0) && k_scale->size(1) == num_kv_heads &&
                    k_scale->size(2) == block_size, "scale shape must be [NB,Hkv,BS]");
    TORCH_CHECK(k_scale->sizes() == v_scale->sizes() && k_scale->strides() == v_scale->strides(), "k/v scale mismatch");
  } else {
    TORCH_CHECK(k_cache.scalar_type() == q.scalar_type(), "cache dtype must match q (or be int8 / fp8 e4m3)");
  }

  const at::cuda::CUDAGuard guard(q.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  auto out = torch::empty_like(q);
  torch::Tensor part_o, part_lse;
  if (num_splits > 1) {
    auto fopts = q.options().dtype(torch::kFloat32);
    part_o = torch::empty({batch, num_q_heads, num_splits, head_dim}, fopts);
    part_lse = torch::empty({batch, num_q_heads, num_splits}, fopts);
  }

  DecodeParams p{};
  p.out = out.data_ptr();
  p.part_o = num_splits > 1 ? part_o.data_ptr<float>() : nullptr;
  p.part_lse = num_splits > 1 ? part_lse.data_ptr<float>() : nullptr;
  p.q = q.data_ptr();
  p.k_cache = k_cache.data_ptr();
  p.v_cache = v_cache.data_ptr();
  p.k_scale = int8_cache ? k_scale->data_ptr<float>() : nullptr;
  p.v_scale = int8_cache ? v_scale->data_ptr<float>() : nullptr;
  p.block_tables = block_tables.data_ptr<int>();
  p.seq_lens = seq_lens.data_ptr<int>();
  p.num_kv_heads = num_kv_heads;
  p.block_size = block_size;
  p.max_blocks_per_seq = block_tables.size(1);
  p.kv_stride_block = k_cache.stride(0);
  p.kv_stride_head = k_cache.stride(1);
  p.kv_stride_tok = k_cache.stride(2);
  p.sc_stride_block = int8_cache ? k_scale->stride(0) : 0;
  p.sc_stride_head = int8_cache ? k_scale->stride(1) : 0;
  p.sc_stride_tok = int8_cache ? k_scale->stride(2) : 0;
  p.partition_size = static_cast<int>(partition_size);
  p.num_splits = static_cast<int>(num_splits);
  p.scale_log2 = static_cast<float>(sm_scale) * kLog2e;

  const KernelCfg cfg{static_cast<int>(version), static_cast<int>(elems_per_lane)};
  if (q.scalar_type() == torch::kHalf) {
    run<__half>(p, kind, batch, num_q_heads, head_dim, group, cfg, stream);
  } else if (q.scalar_type() == torch::kBFloat16) {
    run<__nv_bfloat16>(p, kind, batch, num_q_heads, head_dim, group, cfg, stream);
  } else {
    TORCH_CHECK(false, "q must be fp16 or bf16");
  }
  return out;
}
