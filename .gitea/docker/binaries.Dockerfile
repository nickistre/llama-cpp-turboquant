# syntax=docker/dockerfile:1
# Binary images for .gitea/workflows/binaries.yaml. One target per backend
# (cuda, rocm, vulkan); each is FROM scratch and holds only /opt/llama:
# llama-server, llama-cli, llama-bench, llama-perplexity, test-backend-ops
# and, for a shared build, their .so files (RUNPATH $ORIGIN).
# Use from another image:
#   COPY --from=gitea.house.nickistre.net/home/llama.cpp-custom:<tag> /opt/llama/ /opt/llama/
# The build context is the source tree at the commit to build. The toolchain
# comes from builders.Dockerfile; CI passes BUILDER_SUFFIX=-<hash>, and the
# empty default takes the moving <backend> tag.

ARG BUILDER_REPO=gitea.house.nickistre.net/home/llama.cpp-custom-builder
ARG BUILDER_SUFFIX=

# =============================================================================
# CUDA (nagi: RTX 2070 Mobile, sm_75)
# =============================================================================
FROM ${BUILDER_REPO}:cuda${BUILDER_SUFFIX} AS cuda-build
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
FROM ${BUILDER_REPO}:rocm${BUILDER_SUFFIX} AS rocm-build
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
FROM ${BUILDER_REPO}:vulkan${BUILDER_SUFFIX} AS vulkan-build
WORKDIR /src
COPY . .
ARG BUILD_SHARED_LIBS=ON
RUN BUILD_SHARED_LIBS=${BUILD_SHARED_LIBS} sh .gitea/docker/build.sh -DGGML_VULKAN=ON \
    && cp -a /opt/vulkan-sdk/lib/libvulkan.so.1* /out/opt/llama/

FROM scratch AS vulkan
COPY --from=vulkan-build /out/ /
