#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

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
);

at::Tensor fused_add_layernorm_cuda(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& weight,
    const at::Tensor& bias,
    double eps
) {
    TORCH_CHECK(x.is_cuda() && residual.is_cuda() && weight.is_cuda() && bias.is_cuda(),
                "All tensors must be on CUDA.");
    TORCH_CHECK(x.scalar_type() == at::kFloat && residual.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat,
                "Phase 1 kernel only supports float32 tensors.");
    TORCH_CHECK(x.sizes() == residual.sizes(), "x and residual must have the same shape.");
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dimension.");

    const int64_t D = x.size(-1);
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == D, "weight must have shape [D].");
    TORCH_CHECK(bias.dim() == 1 && bias.size(0) == D, "bias must have shape [D].");

    const auto x_contig = x.contiguous();
    const auto r_contig = residual.contiguous();
    const auto w_contig = weight.contiguous();
    const auto b_contig = bias.contiguous();

    auto out = at::empty_like(x_contig);
    if (x_contig.numel() == 0) {
        return out;
    }

    const int64_t N = x_contig.numel() / D;
    launch_fused_add_layernorm(
        x_contig.data_ptr<float>(),
        r_contig.data_ptr<float>(),
        w_contig.data_ptr<float>(),
        b_contig.data_ptr<float>(),
        out.data_ptr<float>(),
        N,
        D,
        static_cast<float>(eps),
        at::cuda::getCurrentCUDAStream().stream()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return out;
}

TORCH_LIBRARY(cuda_fx_opt, m) {
    m.def("fused_add_layernorm(Tensor x, Tensor residual, Tensor weight, Tensor bias, float eps=1e-5) -> Tensor");
}

TORCH_LIBRARY_IMPL(cuda_fx_opt, CUDA, m) {
    m.impl("fused_add_layernorm", &fused_add_layernorm_cuda);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}