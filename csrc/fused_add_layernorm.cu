#include <cuda_runtime.h>
#include <cstdint>

namespace {

__global__ void fused_add_layernorm_naive_kernel(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int64_t D,
    float eps
) {
    extern __shared__ float smem[];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;

    const float* x_row = x + row * D;
    const float* r_row = residual + row * D;
    float* y_row = out + row * D;

    // Pass 1: Mean
    float local_sum = 0.0f;
    for (int64_t col = tid; col < D; col += blockDim.x) {
        local_sum += x_row[col] + r_row[col];
    }
    smem[tid] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    const float mean = smem[0] / static_cast<float>(D);
    __syncthreads();

    // Pass 2: Variance
    float local_var = 0.0f;
    for (int64_t col = tid; col < D; col += blockDim.x) {
        const float diff = (x_row[col] + r_row[col]) - mean;
        local_var += diff * diff;
    }
    smem[tid] = local_var;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    const float inv_std = rsqrtf((smem[0] / static_cast<float>(D)) + eps);

    // Pass 3: Normalize & store
    for (int64_t col = tid; col < D; col += blockDim.x) {
        const float val = x_row[col] + r_row[col];
        y_row[col] = (val - mean) * inv_std * gamma[col] + beta[col];
    }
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
    constexpr int threads = 256;
    const size_t smem_bytes = threads * sizeof(float);

    fused_add_layernorm_naive_kernel<<<static_cast<unsigned int>(N), threads, smem_bytes, stream>>>(
        x, residual, gamma, beta, out, D, eps
    );
}