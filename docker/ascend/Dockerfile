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

ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-ascend-cann9.0.0-910c@sha256:a6798547d9f766c600d8710271d517f3a25a1035726c59949b8b5b452d081f9a
ARG NPU_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-ascend/packages/transformer-engine-npu/2.13.0/transformer_engine_npu-2.13.0-py3-none-any.whl#sha256=fea5251fb8d151a0bb38fd951fb4d83d7ddf970e95b2235af3d8e8a15855cd6a

# ---------- base stage ----------
FROM ${BUILD_BASE_IMAGE} AS base

# Bash loads CANN, /flagos/bin and the default /opt/flagtree compiler via BASH_ENV.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV TE_FL_SKIP_CUDA=1 NVTE_FRAMEWORK=pytorch NVTE_WITH_CUDA=0 \
    NVTE_WITH_MACA=0 NVTE_WITH_NCCL_EP=0 TE_WITH_NCCL=0 \
    TE_FL_PREFER=flagos TE_FL_REQUIRE_NPU_VENDOR=1 \
    PIP_CONSTRAINT=/opt/te-image/constraints.txt PIP_PROGRESS_BAR=off

ARG NPU_WHEEL_URL

# Freeze the runtime's core versions before installing application dependencies.
# The base image digest fixes these versions; pip must not replace them later.
RUN python -c 'from importlib import metadata; from pathlib import Path; import json; \
    path = Path("/opt/te-image"); path.mkdir(parents=True, exist_ok=True); \
    protected = ("torch", "torch-npu", "torchaudio", "torchvision", "numpy", "flag-gems", "flagcx", "flagtree"); \
    (path / "constraints.txt").write_text("".join(f"{name}=={metadata.version(name)}\n" for name in protected)); \
    packages = {d.metadata["Name"]: d.version for d in metadata.distributions()}; \
    (path / "runtime-packages.json").write_text(json.dumps(packages, indent=2) + "\n")'

# Install the native TE-NPU wheel and its validated Python dependencies.
RUN python -m pip install --no-cache-dir --report /opt/te-image/pip-install-base.json \
        "${NPU_WHEEL_URL}" \
        annotated-types==0.8.0 \
        einops==0.8.2 \
        importlib-metadata==10.2.0 \
        lazy-importer==0.1.0 \
        pydantic==2.14.4 \
        pydantic-core==2.50.5 \
        typing-inspection==0.4.5 \
        zipp==4.1.2

# The uv-managed Python includes this helper outside the venv's PATH.
RUN python -c 'from pathlib import Path; import sys; \
    target = Path(sys.base_prefix) / "bin/python3-config"; assert target.is_file(), target; \
    link = Path(sys.prefix) / "bin/python3-config"; link.exists() or link.symlink_to(target)' \
    && command -v python3-config && python3-config --extension-suffix

WORKDIR /workspace
CMD ["bash"]


# ---------- dev stage ----------
FROM base AS dev

# Install the validated build/test tools, ONNX and model integration dependencies.
# Existing core runtime packages are kept by PIP_CONSTRAINT.
RUN python -m pip install --no-cache-dir --report /opt/te-image/pip-install.json \
        absl-py==2.5.1 \
        annotated-doc==0.0.7 \
        anyio==4.16.0 \
        build==1.6.1 \
        click==8.5.1 \
        cloudpickle==3.1.3 \
        coverage==7.18.0 \
        expecttest==0.3.0 \
        flatbuffers==25.12.19 \
        h11==0.16.0 \
        hf-xet==1.8.0 \
        httpcore2==2.17.0 \
        httpx2==2.17.0 \
        huggingface-hub==2.5.0 \
        iniconfig==2.3.1 \
        markdown==3.11.4 \
        markdown-it-py==4.3.0 \
        mdurl==0.1.2 \
        ml-dtypes==0.5.4 \
        nvdlfw-inspect==0.2.2 \
        onnx==1.23.2 \
        onnx-ir==1.1.0 \
        onnxruntime==1.32.0 \
        onnxruntime-extensions==0.15.2 \
        onnxscript==0.7.2 \
        pluggy==1.7.0 \
        pygments==2.21.0 \
        pyproject-hooks==1.3.3 \
        pytest==8.2.1 \
        pytest-cov==7.1.0 \
        regex==2026.11.30 \
        rich==15.0.0 \
        safetensors==0.8.0 \
        shellingham==1.5.4 \
        six==1.17.0 \
        tensorboard==2.21.0 \
        tensorboard-data-server==0.7.2 \
        tokenizers==0.23.3 \
        torchao==0.13.0 \
        tornado==6.6.1 \
        tqdm==4.70.1 \
        transformers==5.24.1 \
        truststore==0.10.5 \
        typer==0.29.3 \
        werkzeug==3.1.9


# ---------- test stage ----------
FROM dev AS test

# Verify metadata without importing torch: image builds do not need host devices.
RUN python -c 'from importlib import metadata, util; from pathlib import Path; import json; \
    assert metadata.version("transformer-engine-npu") == "2.13.0"; \
    assert metadata.version("flagtree") == "0.7.0+ascend3.5"; \
    assert util.find_spec("triton").origin.startswith("/opt/flagtree/"); \
    packages = sorted(({"name": d.metadata["Name"], "version": d.version} for d in metadata.distributions()), key=lambda item: item["name"].lower()); \
    Path("/opt/te-image/packages.json").write_text(json.dumps(packages, indent=2) + "\n")'

# CI installs the checked-out TE-FL source via .github/scripts/setup_ascend.sh.
# Leave TE_FL_STRICT / TE_FL_PER_OP unset to retain normal fallback behavior.
LABEL maintainer="FlagOS Contributors" \
      description="FlagOS TransformerEngine-FL Ascend CI environment with native TE-NPU" \
      org.opencontainers.image.version="2.17.0"


# ---------- ci stage ----------
# Preserve the existing docker build --target ci interface.
FROM test AS ci
