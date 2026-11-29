# @copyright (c) 2022-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#                 2023-present Artificial Intelligence Research Institute
#                              (AIRI), Russia. All rights reserved.
#
# NNTile is software framework for fast training of big neural networks on
# distributed-memory heterogeneous systems with GPU acceleration.
#
# @file Dockerfile
# NNTile 2.0 sandbox: thin CUDA compiler kit + uv-managed Python environment
# with PyTorch. Published as ghcr.io/nntile/nntile-sandbox and reused by CI
# so every job does not reinstall the toolchain.
#
# There is exactly one set of CUDA math/runtime libraries in the image: the
# ones torch ships (pip nvidia-*-cu12). The toolkit layer provides only nvcc
# and the driver stubs, so the image does not carry a second multi-GB
# libcublas/libcudart tree under /usr/local/cuda. NNTILE_CUDA_FROM_PIP makes
# CMake link CUDA::cublas / CUDA::cudart from the pip trees (see
# cmake/NNTilePreferPipCuda.cmake).
#
# @version 2.0.0

# syntax=docker/dockerfile:1.7

# torch is the cu128 wheel, so the compiler kit must stay CUDA 12.x.
ARG CUDA_VERSION=12.8
ARG PYTHON_VERSION=3.12
ARG TORCH_VERSION=2.9.1
ARG TORCHVISION_VERSION=0.24.1

FROM ubuntu:22.04 AS sandbox

ARG DEBIAN_FRONTEND=noninteractive
ARG CUDA_VERSION
ARG PYTHON_VERSION
ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ARG USER_UID=1000
ARG USER_GID=1000
ARG DOCKERFILE_SHA=unknown

LABEL org.opencontainers.image.source="https://github.com/nntile/nntile" \
      org.opencontainers.image.title="NNTile 2.0 sandbox" \
      org.opencontainers.image.description="CUDA-only NNHaul build/test environment" \
      org.opencontainers.image.licenses="MIT"

# The GPU is exposed through the runner's NVIDIA runtime; a non-NVIDIA base
# image has to opt in explicitly.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Thin toolkit: nvcc, headers, and libcuda stubs only. The PPT packages pull
# cuda-cudart-devel (small) with it, but no cublas/cudnn trees.
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl git gdb lcov \
        ninja-build pkg-config python3 unzip wget vim && \
    cuda_pkg="$(echo "${CUDA_VERSION}" | cut -d. -f1-2 | tr . -)" && \
    curl -fsSLo /tmp/cuda-keyring.deb \
        "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb" && \
    dpkg -i /tmp/cuda-keyring.deb && rm /tmp/cuda-keyring.deb && \
    apt-get update && apt-get install -y --no-install-recommends \
        "cuda-minimal-build-${cuda_pkg}" \
        "cuda-driver-dev-${cuda_pkg}" && \
    rm -rf /var/lib/apt/lists/*

# uv installs and owns the Python environment; no conda layer. The managed
# interpreter lives in a shared directory so the non-root runtime user can
# execute the venv.
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh && \
    uv python install ${PYTHON_VERSION}

# --seed installs pip/setuptools/wheel: uv's default venv is pip-free, but
# the wheel build target and downstream tooling invoke `python -m pip`.
RUN uv venv /opt/venv --python ${PYTHON_VERSION} --seed && \
    uv pip install --python /opt/venv/bin/python \
        "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
        --index-url https://download.pytorch.org/whl/cu128 && \
    uv pip install --python /opt/venv/bin/python \
        "transformers==4.52.4" "diffusers==0.32.2" "numpy==2.5.5" pytest setuptools wheel ninja cmake && \
    test -e /opt/venv/lib/python${PYTHON_VERSION}/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12

# CUDA math/runtime libraries come from the torch dependency tree, never from
# the toolkit.
ENV CUDA_HOME=/usr/local/cuda \
    PATH=/opt/venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    NNTILE_CUDA_FROM_PIP=1 \
    NVIDIA_CUBLAS_LIBRARY_PATH=/opt/venv/lib/python${PYTHON_VERSION}/site-packages/nvidia/cublas/lib \
    NVIDIA_CUBLAS_INCLUDE_PATH=/opt/venv/lib/python${PYTHON_VERSION}/site-packages/nvidia/cublas/include \
    NVIDIA_CUDA_RUNTIME_LIBRARY_PATH=/opt/venv/lib/python${PYTHON_VERSION}/site-packages/nvidia/cuda_runtime/lib \
    NVIDIA_CUDA_RUNTIME_INCLUDE_PATH=/opt/venv/lib/python${PYTHON_VERSION}/site-packages/nvidia/cuda_runtime/include \
    CUDA_nvrtc_LIBRARY=/opt/venv/lib/python${PYTHON_VERSION}/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12 \
    LD_LIBRARY_PATH=/opt/venv/lib/python${PYTHON_VERSION}/site-packages/nvidia/cublas/lib:/opt/venv/lib/python${PYTHON_VERSION}/site-packages/nvidia/cuda_runtime/lib:/opt/venv/lib/python${PYTHON_VERSION}/site-packages/nvidia/cuda_nvrtc/lib:/usr/local/cuda/lib64/stubs:/usr/local/cuda/lib64 \
    CMAKE_CUDA_ARCHITECTURES=70;75;80;86;89;90 \
    UV_LINK_MODE=copy \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1

# Test-only external dependencies are baked in so CI never fetches them.
RUN git clone --depth 1 --branch v3.11.0 \
        https://github.com/catchorg/Catch2.git /tmp/catch2 && \
    cmake -S /tmp/catch2 -B /tmp/catch2/build -GNinja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/opt/deps \
        -DCMAKE_CXX_STANDARD=17 \
        -DCATCH_INSTALL_DOCS=OFF -DCATCH_INSTALL_EXTRAS=ON \
        -DBUILD_TESTING=OFF && \
    cmake --build /tmp/catch2/build -j8 --target install && \
    rm -rf /tmp/catch2 && \
    git clone --depth 1 --branch v3.11.3 \
        https://github.com/nlohmann/json.git /tmp/json && \
    cmake -S /tmp/json -B /tmp/json/build -GNinja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/opt/deps \
        -DJSON_BuildTests=OFF -DJSON_Install=ON && \
    cmake --build /tmp/json/build -j8 --target install && \
    rm -rf /tmp/json && \
    chmod -R a+rX /opt/deps

# Record which Dockerfile produced the image; the GPU job compares this
# against the checked-out Dockerfile so a Dockerfile change cannot be
# validated against a stale branch tag. Kept in the last layer so editing
# the file does not invalidate the expensive torch/toolchain layers.
RUN printf '%s\n' "${DOCKERFILE_SHA}" > /etc/nntile-dockerfile-sha

RUN groupadd -g ${USER_GID} nntile 2>/dev/null || true && \
    useradd -m -u ${USER_UID} -g ${USER_GID} -s /bin/bash nntile 2>/dev/null || true && \
    mkdir -p /workspace && \
    chmod -R a+rX /opt/uv-python /opt/venv && \
    chown -R ${USER_UID}:${USER_GID} /workspace /opt/venv

# Least privilege: CI runs as this user with a read-only root filesystem.
USER ${USER_UID}:${USER_GID}
WORKDIR /workspace
ENTRYPOINT ["/bin/bash", "-lc"]
CMD ["bash"]
