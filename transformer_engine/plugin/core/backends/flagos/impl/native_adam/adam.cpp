// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
// Optional Transformer Engine C API binding for CPU PyTorch + NVIDIA Native Host.
#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <transformer_engine/multi_tensor.h>

namespace {
using transformer_engine::DType;
using transformer_engine::TensorWrapper;
using Lists = std::vector<std::vector<at::Tensor>>;

DType te_dtype(at::ScalarType type) {
  switch (type) {
    case at::kInt:
      return DType::kInt32;
    case at::kFloat:
      return DType::kFloat32;
    case at::kHalf:
      return DType::kFloat16;
    case at::kBFloat16:
      return DType::kBFloat16;
    default:
      TORCH_CHECK(false, "Unsupported TE Adam dtype ", type);
  }
}

void adam(const Lists& lists, const at::Tensor& overflow, const at::Tensor& lr, float beta1,
          float beta2, float epsilon, const at::Tensor& step, int mode, int bias, float decay,
          const at::Tensor& inv_scale, int chunk_size) {
  TORCH_CHECK(chunk_size > 0 && chunk_size % 128 == 0, "Invalid Adam chunk size");
  TORCH_CHECK(lists.size() == 4 || lists.size() == 5, "Expected four or five Adam lists");
  const auto count = lists[0].size();
  TORCH_CHECK(count > 0, "No Adam tensors");
  auto device = overflow.device();
  TORCH_CHECK(device.type() == at::kPrivateUse1, "Expected Native Host tensors");
  auto flagos = pybind11::module_::import("torch").attr("flagos");
  TORCH_CHECK(flagos.attr("current_device")().cast<int>() == device.index(),
              "Adam buffers must be on the current device");
  auto stream = flagos.attr("get_raw_stream")().cast<uintptr_t>();
  std::vector<TensorWrapper> wrappers;
  wrappers.reserve(count * lists.size() + 4);
  auto wrap = [&](const at::Tensor& t, at::ScalarType expected, int64_t n) {
    TORCH_CHECK(t.device() == device && t.scalar_type() == expected && t.is_contiguous() &&
                    t.numel() == n && !t.is_neg(),
                "Invalid TE Adam buffer");
    wrappers.emplace_back(t.data_ptr(), std::vector<size_t>{static_cast<size_t>(n)},
                          te_dtype(t.scalar_type()));
    return wrappers.back().data();
  };
  auto type = lists[0][0].scalar_type();
  TORCH_CHECK(type == at::kFloat || type == at::kHalf || type == at::kBFloat16,
              "Expected floating point gradients");
  std::vector<std::vector<NVTETensor>> buffers(lists.size());
  std::vector<NVTETensor*> rows;
  for (size_t i = 0; i < lists.size(); ++i) {
    TORCH_CHECK(lists[i].size() == count, "Mismatched Adam list sizes");
    for (size_t j = 0; j < count; ++j) {
      buffers[i].push_back(wrap(lists[i][j], i < 2 ? type : at::kFloat, lists[0][j].numel()));
    }
    rows.push_back(buffers[i].data());
  }
  auto launch = lists.size() == 5 ? nvte_multi_tensor_adam_capturable_master_cuda
                                  : nvte_multi_tensor_adam_capturable_cuda;
  launch(chunk_size, wrap(overflow, at::kInt, 1), rows.data(), rows.size(), count,
         wrap(lr, at::kFloat, 1), beta1, beta2, epsilon, wrap(step, at::kInt, 1), mode, bias, decay,
         wrap(inv_scale, at::kFloat, 1), reinterpret_cast<cudaStream_t>(stream));
}
}  // namespace

PYBIND11_MODULE(_native_te_adam, m) { m.def("adam", &adam); }
