# syntax=docker/dockerfile:1
# Derived gfx942 image: rebuilds vLLM's C++ extensions for MI300X and keeps
# the GLM-5.4 model code from the upstream glm54 image.
ARG BASE_IMAGE=vllm/vllm-openai-rocm:glm54

FROM ${BASE_IMAGE} AS build
ARG VLLM_VERSION=v0.32.0
ARG PYTORCH_ROCM_ARCH=gfx942
ARG MAX_JOBS=16
ENV VLLM_TARGET_DEVICE=rocm \
    PYTORCH_ROCM_ARCH=${PYTORCH_ROCM_ARCH} \
    MAX_JOBS=${MAX_JOBS} \
    CMAKE_BUILD_TYPE=Release
RUN git clone --depth 1 --branch ${VLLM_VERSION} \
      https://github.com/vllm-project/vllm.git /tmp/vllm-src && \
    cd /tmp/vllm-src && \
    python3 setup.py build_ext --inplace; \
    test -f /tmp/vllm-src/vllm/_C_stable_libtorch.abi3.so && \
    test -f /tmp/vllm-src/vllm/_moe_C_stable_libtorch.abi3.so && \
    test -f /tmp/vllm-src/vllm/_rocm_C.abi3.so && \
    mkdir -p /out && \
    cp /tmp/vllm-src/vllm/_C_stable_libtorch.abi3.so \
       /tmp/vllm-src/vllm/_moe_C_stable_libtorch.abi3.so \
       /tmp/vllm-src/vllm/_rocm_C.abi3.so /out/

FROM ${BASE_IMAGE}
COPY --from=build /out/ /usr/local/lib/python3.14/dist-packages/vllm/
COPY patches/*.py /opt/gfx942/
RUN python3 /opt/gfx942/apply_gfx942_cpp_patches.py
ENV VLLM_ROCM_USE_AITER=1 \
    VLLM_ROCM_USE_AITER_MOE=1 \
    VLLM_ROCM_USE_SKINNY_GEMM=1 \
    TORCH_COMPILE_DISABLE=1 \
    AITER_BYPASS_TUNE_CONFIG=1
