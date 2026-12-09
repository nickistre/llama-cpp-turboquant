# syntax=docker/dockerfile:1
# Toolchain images for binaries.Dockerfile: base image + apt packages (+ Vulkan SDK).
# Pushed as gitea.house.nickistre.net/home/llama.cpp-custom-builder:<backend>-<hash>, where
# <hash> is the start of this file's sha256, so any change here gives a new builder. The
# binaries workflow builds a missing builder before it compiles, so the per-commit jobs pull
# the toolchain from Gitea instead of Docker Hub.

ARG CUDA_VERSION=12.9.2
ARG ROCM_VERSION=6.4.4

# CUDA (nagi: RTX 2070 Mobile, sm_75)
FROM docker.io/nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS cuda
ENV DEBIAN_FRONTEND=noninteractive
# libnvidia-compute provides libcuda.so.1 for the link step (same as home-kubernetes apps/llamacpp).
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build git libnvidia-compute-595-server \
    && rm -rf /var/lib/apt/lists/*

# ROCm/HIP (taki: RX 7900 XTX, gfx1100)
FROM docker.io/rocm/dev-ubuntu-24.04:${ROCM_VERSION}-complete AS rocm
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build git \
    && rm -rf /var/lib/apt/lists/*

# Vulkan (taki llama-server-vulkan, hina)
FROM docker.io/library/ubuntu:24.04 AS vulkan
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
