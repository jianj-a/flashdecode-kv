import os
import sys

from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# Default to Ada (RTX 40 series, sm_89). Override with e.g. TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9".
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")

cxx_flags = ["/O2", "/std:c++17"] if sys.platform == "win32" else ["-O3", "-std=c++17"]
nvcc_flags = [
    "-O3",
    "-std=c++17",
    "--use_fast_math",
    "-lineinfo",  # keeps source line info for Nsight Compute
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
]

setup(
    name="flashdecode",
    version="0.1.0",
    packages=find_packages(exclude=("tests", "bench")),
    ext_modules=[
        CUDAExtension(
            name="flashdecode._C",
            sources=["csrc/bindings.cpp", "csrc/paged_decode.cu"],
            extra_compile_args={"cxx": cxx_flags, "nvcc": nvcc_flags},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.9",
)
