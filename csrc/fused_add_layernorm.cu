#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kBlockSize = 256;
constexpr int kWarpSize = 32;
constexpr int kNumWarps = kBlockSize / kWarpSize;  // 8 warps per block
constexpr int64_t kMaxSmemFloats = 11264;          // 44 KB dynamic shared mem cap (< 48 KB default limit)

struct WelfordData {
    float count;
    float mean;
    float m2;  // Running sum of squared deviations: sum((x_i - mean)^2)
};

__device__ __forceinline__ void welford_update(WelfordData& state, float val) {
    state.count += 1.0f;
    const float delta = val - state.mean;
    state.mean += delta / state.count;
    const float delta2 = val - state.mean;
    state.m2 += delta * delta2;
}

// Chan's parallel formula for merging two independent Welford states
__device__ __forceinline__ WelfordData welford_combine(WelfordData a, WelfordData b) {
    if (b.count == 0.0f) return a;
    if (a.count == 0.0f) return b;
    const float new_count = a.count + b.count;
    const float delta = b.mean - a.mean;
    const float new_mean = a.mean + delta * (b.count / new_count);
    const float new_m2 = a.m2 + b.m2 + delta * delta * (a.count * b.count / new_count);
    return {new_count, new_mean, new_m2};
}

__device__ __forceinline__ WelfordData warp_reduce_welford(WelfordData val) {
    constexpr unsigned int mask = 0xffffffffu;
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        WelfordData other;
        other.count = __shfl_down_sync(mask, val.count, offset);
        other.mean  = __shfl_down_sync(mask, val.mean,  offset);
        other.m2    = __shfl_down_sync(mask, val.m2,    offset);
        val = welford_combine(val, other);
    }
    return val;
}

template <bool UseVec4, bool UseSmemCache>
__global__ void fused_add_layernorm_v2_kernel(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int64_t D,
    float eps
) {
    extern __shared__ float smem[];
    __shared__ WelfordData warp_results[kNumWarps];
    __shared__ float s_mean;
    __shared__ float s_inv_std;

    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid % kWarpSize;
    const int warp_id = tid / kWarpSize;

    const float* x_row = x + row * D;
    const float* r_row = residual + row * D;
    float* y_row = out + row * D;

    // Pass 1: Read x & residual once, fuse add, accumulate Welford stats, cache sum in shared mem
    WelfordData thread_state{0.0f, 0.0f, 0.0f};

    if constexpr (UseVec4) {
        const int64_t D4 = D / 4;
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const float4* r4 = reinterpret_cast<const float4*>(r_row);
        float4* smem4 = reinterpret_cast<float4*>(smem);

        for (int64_t i = tid; i < D4; i += kBlockSize) {
            const float4 xv = x4[i];
            const float4 rv = r4[i];
            float4 sum;
            sum.x = xv.x + rv.x;
            sum.y = xv.y + rv.y;
            sum.z = xv.z + rv.z;
            sum.w = xv.w + rv.w;

            if constexpr (UseSmemCache) {
                smem4[i] = sum;
            }
            welford_update(thread_state, sum.x);
            welford_update(thread_state, sum.y);
            welford_update(thread_state, sum.z);
            welford_update(thread_state, sum.w);
        }
    } else {
        for (int64_t col = tid; col < D; col += kBlockSize) {
            const float sum = x_row[col] + r_row[col];
            if constexpr (UseSmemCache) {
                smem[col] = sum;
            }
            welford_update(thread_state, sum);
        }
    }

    // Block-wide Welford reduction via warp shuffles (only 2 __syncthreads() total)
    WelfordData warp_state = warp_reduce_welford(thread_state);
    if (lane == 0) {
        warp_results[warp_id] = warp_state;
    }
    __syncthreads();  // Barrier 1: wait for all 8 warps to write their partial stats

    if (warp_id == 0) {
        WelfordData block_state = (lane < kNumWarps) ? warp_results[lane] : WelfordData{0.0f, 0.0f, 0.0f};
        block_state = warp_reduce_welford(block_state);
        if (lane == 0) {
            s_mean = block_state.mean;
            s_inv_std = rsqrtf((block_state.m2 / static_cast<float>(D)) + eps);
        }
    }
    __syncthreads();  // Barrier 2: broadcast mean & inv_std to all warps

    const float mean = s_mean;
    const float inv_std = s_inv_std;

    // Pass 2: Normalize & store (reads cached x + residual from shared mem, zero extra VRAM reads)
    if constexpr (UseVec4) {
        const int64_t D4 = D / 4;
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const float4* r4 = reinterpret_cast<const float4*>(r_row);
        const float4* g4 = reinterpret_cast<const float4*>(gamma);
        const float4* b4 = reinterpret_cast<const float4*>(beta);
        const float4* smem4 = reinterpret_cast<const float4*>(smem);
        float4* y4 = reinterpret_cast<float4*>(y_row);

        for (int64_t i = tid; i < D4; i += kBlockSize) {
            float4 val;
            if constexpr (UseSmemCache) {
                val = smem4[i];
            } else {
                const float4 xv = x4[i];
                const float4 rv = r4[i];
                val.x = xv.x + rv.x;
                val.y = xv.y + rv.y;
                val.z = xv.z + rv.z;
                val.w = xv.w + rv.w;
            }
            const float4 gv = g4[i];
            const float4 bv = b4[i];

            float4 out_val;
            out_val.x = (val.x - mean) * inv_std * gv.x + bv.x;
            out_val.y = (val.y - mean) * inv_std * gv.y + bv.y;
            out_val.z = (val.z - mean) * inv_std * gv.z + bv.z;
            out_val.w = (val.w - mean) * inv_std * gv.w + bv.w;
            y4[i] = out_val;
        }
    } else {
        for (int64_t col = tid; col < D; col += kBlockSize) {
            float val;
            if constexpr (UseSmemCache) {
                val = smem[col];
            } else {
                val = x_row[col] + r_row[col];
            }
            y_row[col] = (val - mean) * inv_std * gamma[col] + beta[col];
        }
    }
}

template <bool UseVec4, bool UseSmemCache>
void dispatch_v2(
    const float* x,
    const float* residual,
    const float* gamma,
    const float* beta,
    float* out,
    int64_t N,
    int64_t D,
    float eps,
    cudaStream_t stream
) {
    if constexpr (UseSmemCache) {
        // Request 64 KB shared / 32 KB L1 carveout on Turing (RTX 2060) so D=4096 fits 3 blocks/SM
        static bool configured = []() {
            cudaFuncSetAttribute(
                fused_add_layernorm_v2_kernel<UseVec4, UseSmemCache>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared
            );
            return true;
        }();
        (void)configured;
    }

    const size_t smem_bytes = UseSmemCache ? static_cast<size_t>(D) * sizeof(float) : 0;
    fused_add_layernorm_v2_kernel<UseVec4, UseSmemCache>
        <<<static_cast<unsigned int>(N), kBlockSize, smem_bytes, stream>>>(
            x, residual, gamma, beta, out, D, eps
        );
}

}  // namespace

void launch_fused_add_layernorm(
    const float* x,
    const float* residual,
    const float* gamma,
    const float* beta,
    float* out,
    int64_t N,
    int64_t D,
    float eps,
    cudaStream_t stream
) {
    auto is_aligned_16 = [](const void* ptr) {
        return (reinterpret_cast<uintptr_t>(ptr) & 15) == 0;
    };

    const bool use_vec4 = (D % 4 == 0) &&
                          is_aligned_16(x) &&
                          is_aligned_16(residual) &&
                          is_aligned_16(gamma) &&
                          is_aligned_16(beta) &&
                          is_aligned_16(out);
    const bool use_smem_cache = (D <= kMaxSmemFloats);

    if (use_vec4 && use_smem_cache) {
        dispatch_v2<true, true>(x, residual, gamma, beta, out, N, D, eps, stream);
    } else if (use_vec4 && !use_smem_cache) {
        dispatch_v2<true, false>(x, residual, gamma, beta, out, N, D, eps, stream);
    } else if (!use_vec4 && use_smem_cache) {
        dispatch_v2<false, true>(x, residual, gamma, beta, out, N, D, eps, stream);
    } else {
        dispatch_v2<false, false>(x, residual, gamma, beta, out, N, D, eps, stream);
    }
}