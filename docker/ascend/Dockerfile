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
ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-ascend-cann9.0.0-910c@sha256:31c1774baa9cf98c6ae3838d587cb3d0d7e1a1811f56c488716c845db1305018
ARG NPU_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-ascend/packages/transformer-engine-npu/2.13.0/transformer_engine_npu-2.13.0-py3-none-any.whl#sha256=37e163ecaf7a1f23d6fda0e1f1fbc0c4564ea0476ecc21e7496e092c2a54e9c2

# ---------- base stage ----------
FROM ${BUILD_BASE_IMAGE} AS base

# Bash loads the runtime's CANN environment and default FlagTree compiler.
SHELL ["/bin/bash", "-c"]
ENV TE_FL_SKIP_CUDA=1 \
    NVTE_FRAMEWORK=pytorch \
    TE_FL_PREFER=flagos \
    TE_FL_REQUIRE_NPU_VENDOR=1

ARG NPU_WHEEL_URL
# Let the vendor wheel resolve its declared dependencies, including einops.
RUN PYTHONPATH=/opt/triton \
    python -m pip install --no-cache-dir \
        "${NPU_WHEEL_URL}"

# Leave strict/per-op policy unset to retain normal backend fallback behavior.
WORKDIR /workspace


# ---------- dev stage ----------
FROM base AS dev

# CI infrastructure only. TE-FL runtime/test dependencies are installed from the
# checkout's .[test] metadata by .github/scripts/setup_ascend.sh.
RUN PYTHONPATH=/opt/triton \
    python -m pip install --no-cache-dir \
        pytest==8.2.1 \
        expecttest \
        coverage \
        pytest-cov \
        tensorboard


# ---------- test stage ----------
FROM base AS test

# Minimal vendor-wheel validation environment; deliberately excludes dev/CI tools.
# Tests of the checked-out TE-FL source install its declared .[test] dependencies.
LABEL description="FlagOS Ascend minimal validation environment with native TE-NPU"
