#!/usr/bin/env bash
set -euo pipefail
: "${TE_INCLUDE_DIR:?Transformer Engine common/include directory}"
: "${TE_LIB_DIR:?Directory containing libtransformer_engine.so}"
: "${TORCH_DIR:?CPU torch package directory}"
: "${OUTPUT_DIR:?Destination on the Python search path}"
mkdir -p "$OUTPUT_DIR"
"${CXX:-g++}" -std=c++17 -O2 -fPIC -shared "$(dirname "$0")/adam.cpp" \
  -I"$TORCH_DIR/include" -I"$TE_INCLUDE_DIR" -I"${CUDA_HOME:-/usr/local/cuda}/include" \
  -I"$(python -c 'import sysconfig;print(sysconfig.get_path("include"))')" \
  -L"$TORCH_DIR/lib" -L"$TE_LIB_DIR" -Wl,-rpath,"$TE_LIB_DIR" \
  -ltorch_python -ltorch_cpu -lc10 -ltransformer_engine -o "$OUTPUT_DIR/_native_te_adam.so"
