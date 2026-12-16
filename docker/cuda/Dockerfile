# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Build the CI image with --target dev.
ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-nvidia-cuda13.0.3:2.3.0@sha256:74ca06c96a1f2f260d5639840684483eaa3c578e6b5c9cb0baa4e2f22a755f9e

# ---------- base stage ----------
FROM ${BUILD_BASE_IMAGE} AS base

SHELL ["/bin/bash", "-c"]
ENV CUDA_HOME=/usr/local/cuda \
    NVTE_FRAMEWORK=pytorch \
    TE_FL_PREFER=flagos

WORKDIR /workspace


# ---------- dev stage ----------
FROM base AS dev

ENV CUDNN_PATH=/flagos/lib/python3.12/site-packages/nvidia/cudnn \
    CPATH=/flagos/lib/python3.12/site-packages/nvidia/nccl/include:/flagos/lib/python3.12/site-packages/nvidia/cudnn/include

# Match CUDA development packages to the runtime's CUDA_VERSION.
RUN CUDA_VERSION_DASH=$(echo "$CUDA_VERSION" | cut -d. -f1,2 | tr '.' '-') \
    && CUBLAS_VERSION=$(dpkg-query -W -f='${Version}' "libcublas-${CUDA_VERSION_DASH}") \
    && CUSPARSE_VERSION=$(dpkg-query -W -f='${Version}' "libcusparse-${CUDA_VERSION_DASH}") \
    && CUSOLVER_VERSION=$(dpkg-query -W -f='${Version}' "libcusolver-${CUDA_VERSION_DASH}") \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        cuda-nvcc-${CUDA_VERSION_DASH} \
        cuda-cudart-dev-${CUDA_VERSION_DASH} \
        libcublas-dev-${CUDA_VERSION_DASH}=${CUBLAS_VERSION} \
        libcusparse-dev-${CUDA_VERSION_DASH}=${CUSPARSE_VERSION} \
        libcusolver-dev-${CUDA_VERSION_DASH}=${CUSOLVER_VERSION} \
        libcurand-dev-${CUDA_VERSION_DASH} \
        cuda-nvrtc-dev-${CUDA_VERSION_DASH} \
        cuda-nvml-dev-${CUDA_VERSION_DASH} \
        cuda-profiler-api-${CUDA_VERSION_DASH} \
    && rm -rf /var/lib/apt/lists/*

# CUDA setup uses --no-deps; prepare CI tools and TE dependencies here.
ARG PIP_INDEX_URL
RUN PYTHONPATH=/opt/triton \
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    python -m pip install --no-cache-dir \
        wheel \
        pytest==8.2.1 \
        pytest-cov \
        tensorboard \
        psutil \
        pydantic \
        importlib-metadata \
        packaging \
        einops \
        onnx \
        onnxscript \
        onnxruntime \
        onnxruntime-extensions \
        transformers \
        torchao==0.13.0 \
    && PYTHONPATH=/opt/triton python -m pip check

# MCore calls python3-config; a wrapper preserves the uv interpreter's prefix.
RUN python -c 'from pathlib import Path; from shlex import quote; import sys; \
    target = Path(sys.base_prefix) / "bin/python3-config"; assert target.is_file(), target; \
    helper = Path(sys.prefix) / "bin/python3-config"; \
    helper.write_text("#!/bin/sh\nexec " + quote(str(target)) + " \"$@\"\n"); helper.chmod(0o755)'


# ---------- test stage ----------
FROM base AS test

LABEL maintainer="FlagOS Contributors" \
      description="FlagOS TransformerEngine-FL CUDA minimal runtime environment"
