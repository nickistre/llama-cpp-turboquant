# syntax=docker/dockerfile:1
# Binary images for .gitea/workflows/binaries.yaml. One target per backend
# (cuda, rocm, vulkan); each is FROM scratch and holds only /opt/llama:
# llama-server, llama-cli, llama-bench, llama-perplexity, test-backend-ops
# and, for a shared build, their .so files (RUNPATH $ORIGIN).
# Use from another image:
#   COPY --from=gitea.house.nickistre.net/home/llama.cpp-custom:<tag> /opt/llama/ /opt/llama/
# The build context is the source tree at the commit to build.

ARG CUDA_VERSION=12.9.2
ARG ROCM_VERSION=6.4.4

# =============================================================================
# CUDA (nagi: RTX 2070 Mobile, sm_75)
# =============================================================================
FROM docker.io/nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS cuda-build
ENV DEBIAN_FRONTEND=noninteractive
# libnvidia-compute provides libcuda.so.1 for the link step (same as home-kubernetes apps/llamacpp).
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build git libnvidia-compute-595-server \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
ARG BUILD_SHARED_LIBS=ON
ARG CUDA_ARCHITECTURES=75
RUN BUILD_SHARED_LIBS=${BUILD_SHARED_LIBS} sh .gitea/docker/build.sh \
      -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES}

FROM scratch AS cuda
COPY --from=cuda-build /out/ /

# =============================================================================
# ROCm/HIP (taki: RX 7900 XTX, gfx1100)
# =============================================================================
FROM docker.io/rocm/dev-ubuntu-24.04:${ROCM_VERSION}-complete AS rocm-build
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
ARG BUILD_SHARED_LIBS=ON
ARG AMDGPU_TARGETS=gfx1100
RUN HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" BUILD_SHARED_LIBS=${BUILD_SHARED_LIBS} \
    sh .gitea/docker/build.sh \
      -DGGML_HIP=ON -DAMDGPU_TARGETS=${AMDGPU_TARGETS} -DGGML_HIP_ROCWMMA_FATTN=OFF

FROM scratch AS rocm
COPY --from=rocm-build /out/ /

# =============================================================================
# Vulkan (taki llama-server-vulkan, hina)
# =============================================================================
FROM docker.io/library/ubuntu:24.04 AS vulkan-build
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates build-essential cmake ninja-build git curl xz-utils \
    && rm -rf /var/lib/apt/lists/*
# noble's glslc is too old for the integer-dot and bf16 shaders; take the
# headers, loader and glslc from the LunarG SDK (same as llamacpp-amd).
ARG VULKAN_SDK_VERSION=1.4.335.0
ARG VULKAN_SDK_SHA256=ccab8047f33ef848e3928c7fdd19987b35da3085ad20178f473acc230fa3c5f2
RUN curl -sSfLo /tmp/vulkansdk.tar.xz \
      https://sdk.lunarg.com/sdk/download/${VULKAN_SDK_VERSION}/linux/vulkansdk-linux-x86_64-${VULKAN_SDK_VERSION}.tar.xz \
    && echo "${VULKAN_SDK_SHA256}  /tmp/vulkansdk.tar.xz" | sha256sum -c - \
    && mkdir -p /opt/vulkan-sdk \
    && tar -xJf /tmp/vulkansdk.tar.xz -C /opt/vulkan-sdk --strip-components=2 \
         ${VULKAN_SDK_VERSION}/x86_64/bin/glslc \
         ${VULKAN_SDK_VERSION}/x86_64/include \
         ${VULKAN_SDK_VERSION}/x86_64/lib \
         ${VULKAN_SDK_VERSION}/x86_64/share/cmake \
    && rm /tmp/vulkansdk.tar.xz
ENV VULKAN_SDK=/opt/vulkan-sdk \
    CMAKE_PREFIX_PATH=/opt/vulkan-sdk \
    PATH=/opt/vulkan-sdk/bin:${PATH}
WORKDIR /src
COPY . .
ARG BUILD_SHARED_LIBS=ON
RUN BUILD_SHARED_LIBS=${BUILD_SHARED_LIBS} sh .gitea/docker/build.sh -DGGML_VULKAN=ON \
    && cp -a /opt/vulkan-sdk/lib/libvulkan.so.1* /out/opt/llama/

FROM scratch AS vulkan
COPY --from=vulkan-build /out/ /
