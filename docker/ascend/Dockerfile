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
ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-ascend-cann9.0.0-910c@sha256:a6798547d9f766c600d8710271d517f3a25a1035726c59949b8b5b452d081f9a
ARG NPU_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-ascend/packages/transformer-engine-npu/2.13.0/transformer_engine_npu-2.13.0-py3-none-any.whl#sha256=fea5251fb8d151a0bb38fd951fb4d83d7ddf970e95b2235af3d8e8a15855cd6a

# ---------- base stage ----------
FROM ${BUILD_BASE_IMAGE} AS base

# Bash loads the runtime's CANN environment and default FlagTree compiler.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV TE_FL_SKIP_CUDA=1 NVTE_FRAMEWORK=pytorch NVTE_WITH_CUDA=0 \
    NVTE_WITH_MACA=0 NVTE_WITH_NCCL_EP=0 TE_WITH_NCCL=0 \
    TE_FL_PREFER=flagos TE_FL_REQUIRE_NPU_VENDOR=1 PIP_PROGRESS_BAR=off

ARG NPU_WHEEL_URL
# Let the vendor wheel resolve its dependencies. Install einops alongside it
# because the current wheel imports einops without declaring that dependency.
RUN python -m pip install --no-cache-dir "${NPU_WHEEL_URL}" einops

# The uv-managed Python provides this helper outside the venv's PATH.
RUN python -c 'from pathlib import Path; import sys; \
    target = Path(sys.base_prefix) / "bin/python3-config"; assert target.is_file(), target; \
    link = Path(sys.prefix) / "bin/python3-config"; link.exists() or link.symlink_to(target)' \
    && command -v python3-config && python3-config --extension-suffix

# Leave strict/per-op policy unset to retain normal backend fallback behavior.
WORKDIR /workspace
CMD ["bash"]
LABEL maintainer="FlagOS Contributors"


# ---------- dev stage ----------
FROM base AS dev

# CI infrastructure only. TE-FL runtime/test dependencies are installed from the
# checkout's .[test] metadata by .github/scripts/setup_ascend.sh.
RUN python -m pip install --no-cache-dir \
    pytest==8.2.1 expecttest coverage pytest-cov build tensorboard

LABEL description="FlagOS TransformerEngine-FL Ascend development and CI environment"


# ---------- test stage ----------
FROM base AS test

# Minimal vendor-wheel validation environment; deliberately excludes dev/CI tools.
# Tests of the checked-out TE-FL source install its declared .[test] dependencies.
LABEL description="FlagOS Ascend minimal validation environment with native TE-NPU"
