from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="cuda-fx-transformer-opt",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    ext_modules=[
        CUDAExtension(
            name="cuda_fx_opt._C",
            sources=[
                "csrc/bindings.cpp",
                "csrc/fused_add_layernorm.cu",
            ],
            extra_compile_args={"nvcc": ["-lineinfo"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)