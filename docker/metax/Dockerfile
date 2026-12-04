# syntax=docker/dockerfile:1.4
# Build from the repository root. Supply the three official Torch-2.10 wheels
# from the accepted MetaX MACA 3.8 archive as an external build context:
# TAG=v2.17.0-metax-ci-$(date +%Y%m%d%H%M)
# docker build --target test --build-context metax_wheels=/path/to/official/wheels \
#   -f docker/metax/Dockerfile -t harbor.baai.ac.cn/flagos-dev/transformer-engine-fl:${TAG} .
ARG METAX_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-metax-maca3.8.1.3:2.3.0@sha256:5f50cffe62f0e142b35f3058e9b869441d5cdffbd5bbb90ae37ced43d54ce628
# ---------- base stage ----------
FROM ${METAX_BASE_IMAGE} AS base

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG PYPI_INDEX=https://mirrors.cloud.tencent.com/pypi/simple
ENV PATH=/opt/te-ci/bin:/flagos/bin:/opt/maca/bin:${PATH} \
    VIRTUAL_ENV=/opt/te-ci PYTHONPATH=/opt/triton \
    PLATFORM=metax GEMS_VENDOR=metax \
    TE_METAX_TE_HOME=/flagos/lib/python3.12/site-packages \
    TE_FL_SKIP_CUDA=1 TE_FL_PREFER=flagos \
    NVTE_WITH_MACA=1 NVTE_WITH_NCCL_EP=0 NVTE_FRAMEWORK=pytorch \
    CUDA_HOME=/opt/maca MACA_HOME=/opt/maca TORCH_DISTRIBUTED_BACKEND=mccl \
    PIP_CONSTRAINT=/opt/te-image/runtime-constraints.txt PIP_PROGRESS_BAR=off

# Preserve the Runtime's accelerator stack while allowing packages to resolve
# their own dependencies. This is not a lockfile for transitive dependencies.
RUN mkdir -p /opt/te-image \
    && /flagos/bin/python - <<'PY_RUNTIME'
from importlib import metadata
from pathlib import Path
import json

packages = {d.metadata["Name"]: d.version for d in metadata.distributions()}
Path("/opt/te-image/runtime-packages.json").write_text(json.dumps(packages, indent=2))
constraints = []
for name in ("torch", "torchvision", "numpy", "triton", "apex", "flash-attn", "flag-gems"):
    try:
        constraints.append(f"{name}=={metadata.version(name)}")
    except metadata.PackageNotFoundError:
        pass
Path("/opt/te-image/runtime-constraints.txt").write_text("\n".join(constraints) + "\n")
PY_RUNTIME

# Use the unmodified official vendor wheels, including their declared test
# dependencies. pip resolves those dependencies; no manual transitive pins.
COPY --from=metax_wheels \
    transformer_engine-2.13.0+b8a251b9.maca3.8.0.0.torch2.10-cp312-cp312-linux_x86_64.whl \
    grouped_gemm-1.1.4+maca3.8.0.0.torch2.10-cp312-cp312-linux_x86_64.whl \
    flash_fusion-0.0.1+maca3.8.0.0.torch2.10-cp312-cp312-linux_x86_64.whl \
    /tmp/metax-wheels/
RUN cd /tmp/metax-wheels \
    && printf '%s\n' 'a9cfb9003a79de610d179687fe4602abb6dcc138e02353334e80b379fb4221a4  flash_fusion-0.0.1+maca3.8.0.0.torch2.10-cp312-cp312-linux_x86_64.whl' \
        '905e6674060a1d14121bc6dfb9c24777b6704dff9ae3b5ee44fedaf59ee2435a  grouped_gemm-1.1.4+maca3.8.0.0.torch2.10-cp312-cp312-linux_x86_64.whl' \
        '8ce9e6eac898c85dd2dbb4f2726c7b64adcbe65f4f3e4f1dcb5cdb06f24cd080  transformer_engine-2.13.0+b8a251b9.maca3.8.0.0.torch2.10-cp312-cp312-linux_x86_64.whl' | sha256sum -c - \
    && /flagos/bin/python -m pip install --no-cache-dir --index-url "${PYPI_INDEX}" \
        --report /opt/te-image/vendor-install.json \
        './transformer_engine-2.13.0+b8a251b9.maca3.8.0.0.torch2.10-cp312-cp312-linux_x86_64.whl[test]' \
        ./grouped_gemm-1.1.4+maca3.8.0.0.torch2.10-cp312-cp312-linux_x86_64.whl \
        ./flash_fusion-0.0.1+maca3.8.0.0.torch2.10-cp312-cp312-linux_x86_64.whl \
        'pytest==8.2.1' \
    && rm -rf /tmp/metax-wheels

# ---------- dev stage ----------
FROM base AS dev

# CI-specific test/build tools; vendor runtime and test dependencies are owned
# by the vendor wheel above. Keep the CI install target separate from /flagos.
RUN /flagos/bin/python -m venv --system-site-packages /opt/te-ci \
    && printf '%s\n' /flagos/lib/python3.12/site-packages \
        > /opt/te-ci/lib/python3.12/site-packages/metax-runtime.pth \
    && python -m pip install --no-cache-dir --index-url "${PYPI_INDEX}" \
        --report /opt/te-image/ci-install.json \
        coverage pytest-cov expecttest pybind11 ninja tensorboard datasets psutil

# The Runtime's uv-managed Python provides python3-config outside the venv.
RUN ln -s "$(python -c 'import sys; print(sys.base_prefix)')/bin/python3-config" \
        /opt/te-ci/bin/python3-config \
    && printf '#!/bin/sh\nexec /opt/te-ci/bin/python -m torch.distributed.run "$@"\n' \
        > /opt/te-ci/bin/torchrun \
    && chmod +x /opt/te-ci/bin/torchrun \
    && if [ ! -e /opt/maca/bin/nvcc ]; then \
        ln -s /opt/maca/tools/cu-bridge/bin/cucc /opt/maca/bin/nvcc; fi \
    && if [ ! -e /opt/maca/bin/gnu ]; then \
        ln -s /opt/maca/tools/cu-bridge/bin/gnu /opt/maca/bin/gnu; fi \
    && python3-config --extension-suffix

# ---------- test stage ----------
FROM dev AS test

# Verify the complete CI environment without requiring GPUs at build time.
RUN python -m pip check \
    && python - <<'PY_VERIFY'
from importlib import metadata, util
from pathlib import Path
import json

assert metadata.version("transformer_engine") == "2.13.0+b8a251b9.maca3.8.0.0.torch2.10"
assert util.find_spec("transformer_engine").origin.startswith("/flagos/")
assert util.find_spec("triton").origin.startswith("/opt/triton/")
packages = {d.metadata["Name"]: d.version for d in metadata.distributions()}
Path("/opt/te-image/packages.json").write_text(json.dumps(packages, indent=2))
PY_VERIFY

# CI loads TE-FL from its checkout. Keep strict/per-op overrides unset so
# backend selection retains FlagOS -> vendor -> reference fallback.
WORKDIR /workspace
CMD ["bash"]
