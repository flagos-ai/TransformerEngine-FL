# Build from the repository root with --target ci.
# See docker/ascend/README.md for the tested environment and dependency inventory.
ARG ASCEND_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-ascend-cann9.0.0-910c@sha256:a6798547d9f766c600d8710271d517f3a25a1035726c59949b8b5b452d081f9a
FROM ${ASCEND_BASE_IMAGE} AS ci

# Bash loads the runtime's BASH_ENV: CANN setup, /flagos/bin and /opt/flagtree.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV TE_FL_SKIP_CUDA=1 NVTE_FRAMEWORK=pytorch NVTE_WITH_CUDA=0 \
    NVTE_WITH_MACA=0 NVTE_WITH_NCCL_EP=0 TE_WITH_NCCL=0 \
    TE_FL_PREFER=flagos TE_FL_REQUIRE_NPU_VENDOR=1 \
    PIP_CONSTRAINT=/opt/te-image/constraints.txt PIP_PROGRESS_BAR=off

COPY docker/ascend/constraints.txt docker/ascend/requirements-ci.txt /opt/te-image/
ARG NPU_WHEEL_URL=https://resource.flagos.net/repository/flagos-pypi-ascend/packages/transformer-engine-npu/2.13.0/transformer_engine_npu-2.13.0-py3-none-any.whl#sha256=fea5251fb8d151a0bb38fd951fb4d83d7ddf970e95b2235af3d8e8a15855cd6a
RUN python -c 'from importlib import metadata; import json, pathlib; \
    packages = {d.metadata["Name"]: d.version for d in metadata.distributions()}; \
    pathlib.Path("/opt/te-image/runtime-packages.json").write_text(json.dumps(packages, indent=2) + "\n")'
RUN python -m pip install --no-cache-dir --report /opt/te-image/pip-install.json \
        -r /opt/te-image/requirements-ci.txt "${NPU_WHEEL_URL}"

# The uv-managed Python includes this helper outside the venv's PATH.
RUN python -c 'from pathlib import Path; import sys; \
    target = Path(sys.base_prefix) / "bin/python3-config"; assert target.is_file(), target; \
    link = Path(sys.prefix) / "bin/python3-config"; link.exists() or link.symlink_to(target)' \
    && command -v python3-config && python3-config --extension-suffix
# Verify metadata without importing torch: image builds do not need host devices.
RUN python -c 'from importlib import metadata, util; from pathlib import Path; import json; \
    assert metadata.version("transformer-engine-npu") == "2.13.0"; \
    assert metadata.version("flagtree") == "0.7.0+ascend3.5"; \
    assert util.find_spec("triton").origin.startswith("/opt/flagtree/"); \
    packages = sorted(({"name": d.metadata["Name"], "version": d.version} for d in metadata.distributions()), key=lambda item: item["name"].lower()); \
    Path("/opt/te-image/packages.json").write_text(json.dumps(packages, indent=2) + "\n")'

# CI installs the checked-out TE-FL source via .github/scripts/setup_ascend.sh.
# Leave TE_FL_STRICT / TE_FL_PER_OP unset to retain normal fallback behavior.
WORKDIR /workspace
CMD ["bash"]
