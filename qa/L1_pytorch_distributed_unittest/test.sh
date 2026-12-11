# Copyright (c) 2022-2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

function error_exit() {
    echo "Error: $1"
    exit 1
}

function test_fail() {
    RET=1
    FAILED_CASES="$FAILED_CASES $1"
    echo "Error: sub-test failed: $1"
}

RET=0
FAILED_CASES=""
DEBUG_TESTS_READY=0

: ${TE_PATH:=/opt/transformerengine}
: ${XML_LOG_DIR:=/logs}
mkdir -p "$XML_LOG_DIR"

if [[ "${PLATFORM:-}" == ascend ]]; then
    # The Ascend launcher supplies TE_TEST_PYTEST_COMMAND for NPU collection.
    ascend_pytest() {
        command python3 - "$@" <<'PY'
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(os.environ["TE_PATH"]) / "tests/test_utils"))
from run_ci_test_group import (
    _all_reported_cases_skipped,
    _pytest_command,
    _selection_plugin_path,
)

report = next(
    (Path(arg.split("=", 1)[1]) for arg in sys.argv[1:] if arg.startswith("--junitxml=")),
    None,
)
if report is not None:
    report.unlink(missing_ok=True)
env = os.environ.copy()
_selection_plugin_path(env)
result = subprocess.run([*_pytest_command(True), *sys.argv[1:]], env=env, check=False)
if result.returncode == 5 and report is not None and _all_reported_cases_skipped(report):
    print(f"[SKIP] {report.name}: all reported cases skipped", flush=True)
    raise SystemExit(0)
raise SystemExit(128 - result.returncode if result.returncode < 0 else result.returncode)
PY
    }

    python3() {
        if [[ "${1:-}" == -m && "${2:-}" == pytest ]]; then
            shift 2
            ascend_pytest "$@"
        else
            command python3 "$@"
        fi
    }

    pytest() {
        ascend_pytest "$@"
    }
fi

# The current CUDA 12.8 test container hits a fused-attention runtime loader
# issue, so keep the distributed numerics suite on the unfused attention path.
export NVTE_FLASH_ATTN="${NVTE_FLASH_ATTN:-0}"
export NVTE_FUSED_ATTN="${NVTE_FUSED_ATTN:-0}"
export NVTE_UNFUSED_ATTN="${NVTE_UNFUSED_ATTN:-1}"

# Make CUDA runtime libraries discoverable for fused attention kernels. Only a
# build with TE's native CUDA library needs this; with TE_FL_SKIP_CUDA=1 the
# vendor stack brings its own CUDA-compatible runtime, and putting
# /usr/local/cuda/lib64 first shadows it (KunlunXin: "The NVIDIA driver on your
# system is too old", every distributed file fails to collect).
if [ "${TE_FL_SKIP_CUDA:-0}" != "1" ]; then
    if [ -z "${CUDA_HOME:-}" ]; then
        if [ -d /usr/local/cuda ]; then
            export CUDA_HOME=/usr/local/cuda
        elif [ -d /usr/local/cuda-12.8 ]; then
            export CUDA_HOME=/usr/local/cuda-12.8
        fi
    fi
    export CUDA_PATH="${CUDA_PATH:-${CUDA_HOME:-}}"

    CUDA_LIB_DIRS=()
    for path in \
        "${CUDA_HOME:-}/lib64" \
        "${CUDA_HOME:-}/targets/x86_64-linux/lib" \
        "$(python3 - <<'PY'
import site
from pathlib import Path

for root in site.getsitepackages():
    candidate = Path(root) / "torch" / "lib"
    if candidate.exists():
        print(candidate)
        break
PY
    )" \
        "$(python3 - <<'PY'
import site
from pathlib import Path

for root in site.getsitepackages():
    candidate = Path(root) / "nvidia" / "cuda_runtime" / "lib"
    if candidate.exists():
        print(candidate)
        break
PY
    )"; do
        if [ -n "$path" ] && [ -d "$path" ]; then
            CUDA_LIB_DIRS+=("$path")
        fi
    done

    if [ "${#CUDA_LIB_DIRS[@]}" -gt 0 ]; then
        CUDA_LIB_PATH="$(IFS=:; echo "${CUDA_LIB_DIRS[*]}")"
        export LD_LIBRARY_PATH="${CUDA_LIB_PATH}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi

    python3 - <<'PY'
import ctypes

for name in ("libcudart.so", "libcudart.so.12"):
    try:
        ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
        print(f"[CUDA] Preloaded {name}")
        break
    except OSError as exc:
        print(f"[CUDA] Failed to preload {name}: {exc}")
PY
fi


# It is not installed as a requirement,
# because it is not available on PyPI.
# --force-reinstall swaps the installed copy only after the new one is built, so
# a refused install (PEP 668 on Enflame) or no network keeps the image's copy
# instead of silently skipping the debug steps. Readiness is the import alone.
pip install --force-reinstall --no-deps git+https://github.com/NVIDIA/nvidia-dlfw-inspect.git || \
    echo "Warning: could not reinstall nvdlfw-inspect; keeping the installed copy if any"
if python3 -c "import nvdlfw_inspect.api" >/dev/null 2>&1; then
    DEBUG_TESTS_READY=1
else
    echo "Warning: nvdlfw_inspect is unavailable; debug numerics test will be skipped"
fi

# Images that mark Python as externally managed (PEP 668) refuse pip; keep
# the image's pytest in that case instead of aborting the whole suite.
pip3 install pytest==8.2.1 || python3 -c "import pytest" || error_exit "Failed to install pytest"

run_test_step() {
    local xml_file=$1
    local test_path=$2
    local cmd=$3
    local label=$4

    # Platform ignores live in .github/configs/<platform>.yml (ignored_tests);
    # the CI runner applies them to every pytest call below. Do not filter here.
    echo "-------------------------------------------------------"
    echo "[RUN] Executing: $label"
    eval "$cmd" || test_fail "$label"
}

# Keep shared QA complete; platform-specific quarantines live in platform YAML.
run_test_step "pytest_test_sanity.xml" "$TE_PATH/tests/pytorch/distributed/test_sanity.py" \
"python3 -m pytest -v -s --junitxml=$XML_LOG_DIR/pytest_test_sanity.xml $TE_PATH/tests/pytorch/distributed/test_sanity.py" \
"test_sanity.py"
run_test_step "pytest_test_parallel_cross_entropy.xml" "$TE_PATH/tests/pytorch/distributed/test_parallel_cross_entropy.py" \
"python3 -m pytest -v -s --junitxml=$XML_LOG_DIR/pytest_test_parallel_cross_entropy.xml $TE_PATH/tests/pytorch/distributed/test_parallel_cross_entropy.py" \
"test_parallel_cross_entropy.py"
run_test_step "pytest_test_numerics.xml" "$TE_PATH/tests/pytorch/distributed/test_numerics.py" \
"python3 -m pytest -v -s --junitxml=$XML_LOG_DIR/pytest_test_numerics.xml $TE_PATH/tests/pytorch/distributed/test_numerics.py" \
"test_numerics.py"
run_test_step "pytest_test_numerics_exact.xml" "$TE_PATH/tests/pytorch/distributed/test_numerics_exact.py" \
"python3 -m pytest -v -s --junitxml=$XML_LOG_DIR/pytest_test_numerics_exact.xml $TE_PATH/tests/pytorch/distributed/test_numerics_exact.py" \
"test_numerics_exact.py"
run_test_step "pytest_test_fusible_ops.xml" "$TE_PATH/tests/pytorch/distributed/test_fusible_ops.py" \
"python3 -m pytest -v -s --junitxml=$XML_LOG_DIR/pytest_test_fusible_ops.xml $TE_PATH/tests/pytorch/distributed/test_fusible_ops.py" \
"test_fusible_ops.py"
run_test_step "pytest_test_torch_fsdp2.xml" "$TE_PATH/tests/pytorch/distributed/test_torch_fsdp2.py" \
"python3 -m pytest -v -s --junitxml=$XML_LOG_DIR/pytest_test_torch_fsdp2.xml $TE_PATH/tests/pytorch/distributed/test_torch_fsdp2.py" \
"test_torch_fsdp2.py"
run_test_step "pytest_test_comm_gemm_overlap.xml" "$TE_PATH/tests/pytorch/distributed/test_comm_gemm_overlap.py" \
"python3 -m pytest -v -s --junitxml=$XML_LOG_DIR/pytest_test_comm_gemm_overlap.xml $TE_PATH/tests/pytorch/distributed/test_comm_gemm_overlap.py" \
"test_comm_gemm_overlap.py"
run_test_step "pytest_test_fusible_ops_with_userbuffers.xml" "$TE_PATH/tests/pytorch/distributed/test_fusible_ops_with_userbuffers.py" \
"python3 -m pytest -v -s --junitxml=$XML_LOG_DIR/pytest_test_fusible_ops_with_userbuffers.xml $TE_PATH/tests/pytorch/distributed/test_fusible_ops_with_userbuffers.py" \
"test_fusible_ops_with_userbuffers.py"
# Context-parallel attention remains outside this restoration: it has an
# existing L3 FlashAttention-version QA entry with its own setup requirements.
# python3 -m pytest -v -s --junitxml=$XML_LOG_DIR/pytest_test_attention_with_cp.xml $TE_PATH/tests/pytorch/attention/test_attention_with_cp.py || test_fail "test_attention_with_cp.py"
run_test_step "pytest_test_cp_utils.xml" "$TE_PATH/tests/pytorch/attention/test_cp_utils.py" \
"python3 -m pytest -v -s --junitxml=$XML_LOG_DIR/pytest_test_cp_utils.xml $TE_PATH/tests/pytorch/attention/test_cp_utils.py" \
"test_cp_utils.py"
run_test_step "pytest_test_cast_master_weights_to_fp8.xml" "$TE_PATH/tests/pytorch/distributed/test_cast_master_weights_to_fp8.py" \
"python3 -m pytest -v -s --junitxml=$XML_LOG_DIR/pytest_test_cast_master_weights_to_fp8.xml $TE_PATH/tests/pytorch/distributed/test_cast_master_weights_to_fp8.py" \
"test_cast_master_weights_to_fp8.py"


# These pytest drivers launch their own worker processes. Do not wrap them in
# another torchrun: EP checks >=4 GPUs, and Newton-Schulz checks >=2 GPUs plus
# a TE build linked with cuSolverMp before launching its workers.
run_test_step "pytest_test_ep.xml" "$TE_PATH/tests/pytorch/distributed/test_ep.py" \
"python3 -m pytest -v -s --junitxml=$XML_LOG_DIR/pytest_test_ep.xml $TE_PATH/tests/pytorch/distributed/test_ep.py" \
"test_ep.py"
run_test_step "pytest_test_newton_schulz.xml" "$TE_PATH/tests/pytorch/distributed/test_newton_schulz.py" \
"python3 -m pytest -v -s --junitxml=$XML_LOG_DIR/pytest_test_newton_schulz.xml $TE_PATH/tests/pytorch/distributed/test_newton_schulz.py" \
"test_newton_schulz.py"


# debug tests


# Config with the dummy feature which prevents nvinspect from being disabled.
# Nvinspect will be disabled if no feature is active.
: ${NVTE_TEST_NVINSPECT_DUMMY_CONFIG_FILE:=$TE_PATH/tests/pytorch/debug/test_configs/dummy_feature.yaml}
: ${NVTE_TEST_NVINSPECT_FEATURE_DIRS:=$TE_PATH/transformer_engine/debug/features}

# Both debug steps need nvdlfw_inspect; the second runs the standard numerics
# tests with debug initialized.
if [ "$DEBUG_TESTS_READY" -eq 1 ]; then
    run_test_step "pytest_test_distributed.xml" "$TE_PATH/tests/pytorch/debug/test_distributed.py" \
    "pytest -v -s --junitxml=$XML_LOG_DIR/pytest_test_distributed.xml $TE_PATH/tests/pytorch/debug/test_distributed.py --feature_dirs=$NVTE_TEST_NVINSPECT_FEATURE_DIRS" \
    "debug test_distributed.py"
    run_test_step "pytest_test_numerics_2.xml" "$TE_PATH/tests/pytorch/distributed/test_numerics.py" \
    "NVTE_TEST_NVINSPECT_ENABLED=1 NVTE_TEST_NVINSPECT_CONFIG_FILE=$NVTE_TEST_NVINSPECT_DUMMY_CONFIG_FILE NVTE_TEST_NVINSPECT_FEATURE_DIRS=$NVTE_TEST_NVINSPECT_FEATURE_DIRS pytest -v -s --junitxml=$XML_LOG_DIR/pytest_test_numerics_2.xml $TE_PATH/tests/pytorch/distributed/test_numerics.py" \
    "test_numerics.py (debug)"
else
    echo "Skipping debug test_distributed.py and test_numerics.py because nvdlfw_inspect is unavailable"
fi

if [ "$RET" -ne 0 ]; then
    echo "Error in the following test cases:$FAILED_CASES"
    exit 1
fi
echo "All tests passed"
exit 0
