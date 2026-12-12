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

# Build the CI image from the repository root with --target dev.
ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-hygon-dtk26.04@sha256:1f54fcf758dd6bcde7217b6080f9ec1b0fd143c85a2760d5077016786cc22c03
ARG TE_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-hygon/packages/transformer-engine/2.14.1%2Bdtk2604.torch2100.2612011526.g5d6bbd/transformer_engine-2.14.1%2Bdtk2604.torch2100.2612011526.g5d6bbd-cp310-cp310-manylinux_2_28_x86_64.whl#sha256=5b7a908786339285bd04b61323e8f6090b38d1c18c0256efc3da1c802efba0d0

# ---------- base stage ----------
FROM ${BUILD_BASE_IMAGE} AS base

SHELL ["/bin/bash", "-c"]
ENV TE_FL_SKIP_CUDA=1 \
    NVTE_FRAMEWORK=pytorch \
    TE_FL_PREFER=flagos

ARG TE_WHEEL_URL
# Let the vendor wheel resolve its declared runtime dependencies.
RUN PYTHONPATH=/opt/triton \
    python3 -m pip install --no-cache-dir \
        "${TE_WHEEL_URL}"

WORKDIR /workspace


# ---------- dev stage ----------
FROM base AS dev

# CI tools and dependencies required by the checkout's PyTorch test suites.
# Hygon PyTorch 2.10 requires NumPy 1.x; use the compatible ml-dtypes build.
RUN PYTHONPATH=/opt/triton \
    python3 -m pip install --no-cache-dir \
        ml-dtypes==0.5.4 \
        onnxscript \
        regex \
        transformers \
        torchao==0.13 \
        onnxruntime \
        onnxruntime-extensions \
        pytest==8.2.1 \
        expecttest \
        coverage \
        pytest-cov \
        tensorboard \
        psutil \
    && python3 -m pip check


# ---------- test stage ----------
FROM base AS test

# Minimal environment for validating the native Hygon wheel.
LABEL description="FlagOS Hygon minimal validation environment with native TE"
