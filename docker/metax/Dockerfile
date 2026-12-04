# syntax=docker/dockerfile:1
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

# Place the three official wheels under docker/metax/wheels/ (see README.md).
# From the repository root:
# docker build --target test -t harbor.baai.ac.cn/flagos-dev/transformer-engine-fl:v2.17.0-metax-ci-20261204 docker/metax
ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-metax-maca3.8.1.3:2.3.0@sha256:5f50cffe62f0e142b35f3058e9b869441d5cdffbd5bbb90ae37ced43d54ce628
ARG PYPI_INDEX=https://mirrors.cloud.tencent.com/pypi/simple

# ---------- base stage ----------
FROM ${BUILD_BASE_IMAGE} AS base

USER root
SHELL ["/bin/bash", "-c"]

ENV PATH=/opt/te-ci/bin:/flagos/bin:/opt/maca/bin:${PATH} \
    VIRTUAL_ENV=/opt/te-ci \
    PYTHONPATH=/opt/triton \
    PLATFORM=metax \
    GEMS_VENDOR=metax \
    TE_METAX_TE_HOME=/flagos/lib/python3.12/site-packages \
    TE_FL_SKIP_CUDA=1 \
    TE_FL_PREFER=flagos \
    NVTE_WITH_MACA=1 \
    NVTE_WITH_NCCL_EP=0 \
    NVTE_FRAMEWORK=pytorch \
    CUDA_HOME=/opt/maca \
    MACA_HOME=/opt/maca \
    TORCH_DISTRIBUTED_BACKEND=mccl

# Install the official MetaX TE wheels for Runtime PyTorch 2.10.
# Do not resolve dependencies here: accelerator packages come from Runtime.
COPY wheels/ /tmp/official-metax-wheels/wheels/
COPY official-wheels.sha256 /tmp/official-metax-wheels/
RUN cd /tmp/official-metax-wheels \
    && sha256sum -c official-wheels.sha256 \
    && /flagos/bin/python -m pip install --no-deps wheels/*.whl \
    && rm -rf /tmp/official-metax-wheels

# ---------- dev stage ----------
FROM base AS dev

ARG PYPI_INDEX

# TE-FL is loaded from the CI checkout. This venv holds only CI dependencies;
# the unmodified vendor TE remains in the Runtime's /flagos environment.
COPY requirements-ci.txt official-wheels.json /opt/te-image/
RUN /flagos/bin/python -m venv --system-site-packages /opt/te-ci \
    && printf '%s\n' /flagos/lib/python3.12/site-packages \
       > /opt/te-ci/lib/python3.12/site-packages/metax-runtime.pth \
    && python -m pip install --no-cache-dir --index-url "${PYPI_INDEX}" \
       --no-deps -r /opt/te-image/requirements-ci.txt

# Provide the Python build and distributed test entrypoints.
RUN ln -s "$(python -c 'import sys; print(sys.base_prefix)')/bin/python3-config" \
       /opt/te-ci/bin/python3-config \
    && printf '#!/bin/sh\nexec /opt/te-ci/bin/python -m torch.distributed.run "$@"\n' \
       > /opt/te-ci/bin/torchrun \
    && chmod +x /opt/te-ci/bin/torchrun

# Verify the Runtime compiler and provide its existing compiler entrypoints.
RUN python -c 'import triton; assert triton.__version__.startswith("3.6.0"); print(triton.__file__)' \
    && if [ ! -e /opt/maca/bin/nvcc ]; then \
         ln -s /opt/maca/tools/cu-bridge/bin/cucc /opt/maca/bin/nvcc; fi \
    && if [ ! -e /opt/maca/bin/gnu ]; then \
         ln -s /opt/maca/tools/cu-bridge/bin/gnu /opt/maca/bin/gnu; fi \
    && python -m pip freeze --all > /opt/te-image/requirements.lock \
    && python3-config --extension-suffix


# ---------- test stage ----------
FROM dev AS test

# Keep the CI dependencies; TE-FL is installed from the checkout at test time.
LABEL org.opencontainers.image.title="TransformerEngine-FL MetaX CI dependencies" \
      org.opencontainers.image.version="v2.17.0-metax-ci-20261204" \
      io.flagos.metax.runtime="3.8.1.3" \
      io.flagos.tefl.preinstalled="false"

WORKDIR /workspace
CMD ["bash"]
