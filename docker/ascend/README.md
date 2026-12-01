# Ascend 910C CI 镜像

本镜像将通过 FlagOS 优先、允许 fallback 的 L2 CI 环境写成可重建的 Dockerfile。基线为 CANN 9.0.0 runtime，直接安装原生 TE-NPU wheel 和固定版本 CI 依赖，TE-FL 由流水线从当前检出的源码安装。

CI 配置使用的镜像名为：

```text
harbor.baai.ac.cn/flagos-dev/transformer-engine-fl:v2.17.0-ascend-ci-20261201
```

该标签已于 2026 年 12 月 1 日推送到 Harbor。发布后的 manifest digest 为：

```text
sha256:58ebc78d33f5ccdd3cb04e9973440b176943d2d3b7e910a877fc413ec03535ec
```

## Runtime 基线与内置内容

Runtime 标签为 `harbor.baai.ac.cn/flagos-runtime/flagos-runtime-ascend-cann9.0.0-910c:2.3.0`。Dockerfile 固定使用 2026 年 12 月 1 日拉取并验证的 digest：

```text
sha256:a6798547d9f766c600d8710271d517f3a25a1035726c59949b8b5b452d081f9a
```

| 类别 | Runtime 原生内容 |
| --- | --- |
| 系统 | Ubuntu 24.04.4 LTS，aarch64，glibc 2.39 |
| Python | Python 3.11.15，uv 管理的解释器，虚拟环境 `/flagos` |
| Ascend SDK | CANN 9.0.0、A3 算子包、NNAL ATB / ASDSIP 9.0.0 |
| PyTorch | torch `2.10.0+cpu`、torch-npu `2.10.0` |
| 音视频库 | torchaudio `2.10.0+cpu`、torchvision `0.25.0+cpu` |
| 默认编译器 | FlagTree `0.7.0+ascend3.5`，位于 `/opt/flagtree`；其 `triton.__version__` 为 `3.5.1` |
| 可切换编译器 | `/opt/triton` 中的 Triton `3.5.0`、triton_ascend `3.2.1` |
| FlagOS 算子与通信 | FlagGems `5.4.0`、FlagCX `0.14.0+cann9.0.0.910c`、cann-shmem `1.6.0`、HCCL |
| 数值计算 | NumPy `1.26.4`、SciPy `1.17.1`、SymPy `1.14.0`、ml-dtypes `0.4.1` |
| 常用 Python 库 | attrs `24.2.0`、decorator `5.3.1`、psutil `6.0.0`、PyYAML `6.0.1`、packaging `26.3` |
| 构建工具 | GCC/G++ `13.3.0`、CMake `3.28.3`、Ninja `1.13.0`、make、pybind11 `3.0.3`、CANN ccec / bisheng |
| 包管理 | pip `26.3`、uv `0.11.30`、setuptools `84.2.1`、wheel `0.48.0` |
| 工具与分析组件 | git `2.43.0`、curl、MindStudio 工具、ms-service-profiler `26.0.0`、OpenTelemetry exporter 等 |

Runtime 不预装 `transformer_engine` 或 `transformer_engine_npu`。NPU 驱动、设备节点由宿主机提供；本轮实测宿主驱动为 26.1.1。

默认 Bash 环境通过 `BASH_ENV=/etc/bash_env.sh` 加载 `/etc/profile.d/vendor.sh` 和 `zz-flagos.sh`，设置 CANN 动态库路径、`/flagos/bin` 和 `/opt/flagtree`。因此 Dockerfile 显式使用 Bash 执行构建步骤。使用容器时也应通过 `bash -c` 启动 Python，直接替换成 Python 入口会绕过这套初始化。

容器中可执行 `compiler` 查看编译器状态、`compiler triton` 切换到独立 Triton、`compiler flagtree` 切回默认 FlagTree。固定依赖文件针对默认 FlagTree 环境；更换编译器版本需同步调整约束并重新验证。

## 使用的原生 TE wheel

| 项目 | 内容 |
| --- | --- |
| 包名与版本 | `transformer_engine_npu==2.13.0` |
| 文件 | `transformer_engine_npu-2.13.0-py3-none-any.whl` |
| 下载地址 | [FlagOS 原生 TE-NPU wheel](https://resource.flagos.net/repository/flagos-pypi-ascend/packages/transformer-engine-npu/2.13.0/transformer_engine_npu-2.13.0-py3-none-any.whl) |
| SHA-256 | `fea5251fb8d151a0bb38fd951fb4d83d7ddf970e95b2235af3d8e8a15855cd6a` |
| wheel 类型 | 纯 Python，`py3-none-any`，不包含 `.so` |
| 声明的依赖 | Python ≥3.8，torch ≥2.1.0，pydantic，importlib-metadata ≥1.0，packaging |

Dockerfile 使用带 `#sha256=` 的下载地址，由 pip 校验 wheel。包版本 2.13.0 不要求 Torch 也为 2.13.0，本轮配套使用 Torch / torch-npu 2.10.0。wheel 使用的 `einops` 未在其元数据中声明，因此本镜像明确补齐。

不再从旧 TE 镜像复制 site-packages，也不再安装另一个平台仓库中的 TE-FL release wheel。`.github/scripts/setup_ascend.sh` 在测试开始前安装当前检出的 TE-FL 源码，避免 CI 镜像中固化旧提交。

## 新增与更新的依赖

固定清单为 [requirements-ci.txt](requirements-ci.txt)，来自 `te-ascend-ci-flagos-20261201` 容器与原始 runtime 的逐包差异：52 个新增依赖，以及 1 个已有依赖更新；原生 TE-NPU wheel 单独按 URL 安装，TE-FL 源码不计入清单。

| 用途 | 主要新增包与版本 |
| --- | --- |
| 原生 TE 与 Python 层 | einops `0.8.2`、pydantic `2.14.4`、pydantic-core `2.50.5`、importlib-metadata `10.2.0` |
| 测试和覆盖率 | pytest `8.2.1`、expecttest `0.3.0`、coverage `7.18.0`、pytest-cov `7.1.0` |
| 导出与 ONNX | onnx `1.23.2`、onnxscript `0.7.2`、onnx-ir `1.1.0`、onnxruntime `1.32.0`、onnxruntime-extensions `0.15.2` |
| 模型与量化测试 | transformers `5.24.1`、torchao `0.13.0`、tokenizers `0.23.3`、huggingface-hub `2.5.0`、safetensors `0.8.0` |
| 调试 | nvdlfw-inspect `0.2.2` |
| MCore 与序列化 | six `1.17.0`、regex `2026.11.30`、tensorboard `2.21.0`、cloudpickle `3.1.3`、tornado `6.6.1` |
| Python 构建 | build `1.6.1`、pyproject-hooks `1.3.3` |
| 已有包更新 | ml-dtypes `0.4.1 → 0.5.4`，与实测 ONNX 依赖环境一致 |

清单还固定了上述包引入的传递依赖，包括 anyio、absl-py、annotated-types、flatbuffers、pluggy、zipp、typing-inspection 和相关网络、命令行、日志组件。完整名称和版本以 `requirements-ci.txt` 为准，避免构建时重新解析出另一套版本。

[constraints.txt](constraints.txt) 保护 runtime 的 Torch、torch-npu、torchaudio、torchvision、NumPy、FlagGems、FlagCX 和 FlagTree 版本，安装新增依赖时不替换这些核心组件。原有 attrs、psutil、SciPy 等也沿用 runtime 版本，没有照搬旧 Dockerfile 中未经本轮验证的升级。

另外，将底层 Python 自带的 `python3-config` 链接到虚拟环境的 `bin`，供 CI 构建扩展时使用。镜像不包含先前测试日志、源码 checkout、训练数据、checkpoint、设备分配和代理凭据。

构建产生以下环境记录：

| 镜像内路径 | 内容 |
| --- | --- |
| `/opt/te-image/runtime-packages.json` | 安装 TE 与 CI 依赖之前，Bash 初始化环境下可发现的 runtime Python 包版本 |
| `/opt/te-image/packages.json` | 构建完成后的 Python 包版本 |
| `/opt/te-image/pip-install.json` | pip 安装报告，包括下载来源及制品校验信息 |
| `/opt/te-image/requirements-ci.txt` | 固定的新增和更新依赖 |
| `/opt/te-image/constraints.txt` | runtime 核心组件约束 |

## 后端默认行为

镜像设置 `TE_FL_PREFER=flagos`，不设置 `TE_FL_STRICT`、`TE_FL_PER_OP`、`TE_FL_ALLOW_VENDORS` 或 `TE_FL_DENY_VENDORS`，保持 TE-FL 正常 fallback。FlagOS 优先不等于单后端：可用候选还包括 NPU vendor 和 Reference，缺少能力或实现抛出异常时由调度器回退。

在本轮验证的 TE-FL 提交中，`TE_FL_STRICT=0` 会关闭运行时 fallback，因此不要将上一轮单后端测试的该配置带入镜像。也不应将物理 NPU 编号或 `DISTRIBUTED_BACKEND=hccl` 固化到镜像；MCore 本轮使用入口默认的 `nccl` 参数运行成功。

## 构建与检查

从仓库根目录构建 Linux arm64 的 `ci` 目标：

```bash
docker build --target ci -f docker/ascend/Dockerfile \
  -t harbor.baai.ac.cn/flagos-dev/transformer-engine-fl:v2.17.0-ascend-ci-20261201 .
```

有代理时可额外传入 `--build-arg HTTP_PROXY --build-arg HTTPS_PROXY`，读取已导出的环境变量，不要把凭据写入 Dockerfile。此文件专用于 CI 环境，不再提供旧版 `release` / `dev` 目标。

无设备检查依赖与编译器路径：

```bash
docker run --rm \
  harbor.baai.ac.cn/flagos-dev/transformer-engine-fl:v2.17.0-ascend-ci-20261201 \
  bash -c 'python3-config --extension-suffix; python -c "import triton; print(triton.__version__, triton.__file__)"'
```

NPU 功能检查需额外挂载空闲设备、`/dev/davinci_manager`、`/dev/devmm_svm`、`/dev/hisi_hdc` 和宿主驱动。CI 的四卡配置继续由 `.github/configs/ascend.yml` 管理。确认设备可用后执行仓库 setup 脚本和测试入口；镜像本身没有预装 `transformer_engine`，在 setup 前无法直接导入 TE-FL。

`pip check` 并非当前 runtime 的干净基线：原镜像已有 MindStudio、ms-service-profiler 等工具的缺依赖，以及 profiler 的 OpenTelemetry exporter 版本声明冲突。新增镜像保留这些已知情况，不通过修改无关工具依赖掩盖它们。

## 验证来源与结果

配置分支基于 `BrianPei/TransformerEngine-FL` 的 main 提交 `415a7f39202ace3d7c11b8eed57375b688235861`。依赖选择依据为 PR #163 提交 `e211f1882378089a07f855e3a296f661613107fc` 上的实际容器环境，不能将该代码提交的测试结果当作所有 main 代码的测试结果。

FlagOS 优先、允许 fallback 的环境验证结果如下，沿用 Ascend 平台原始 L2 ignore 清单：

| 测试组 | 退出码 | 耗时秒 |
| --- | ---: | ---: |
| Unit | 0 | 1534.5 |
| Debug | 0 | 101.4 |
| Distributed | 0 | 212.5 |
| ONNX | 0 | 77.9 |
| MCore | 0 | 176.3 |

JUnit 原始记录共 4963 项通过、0 失败、0 错误、33927 跳过；跳过与配置排除不算通过覆盖。MCore 完成 4 步训练并保存 checkpoint。该结果证明测试组合环境可运行，不代表 FlagOS 或原生 vendor 单独实现了所有算子。

实测日志位于验证宿主机的 `/root/te-ci-runs/20261201-e211f188/flagos/logs/fallback-20261201/`。Dockerfile 的实际构建和镜像检查日志保存于 `/root/te-ci-runs/ascend-image-refresh-20261201/`，与完整 L2 实测日志分开。

本次新 Dockerfile 已在 Ascend 宿主机上实际构建成功，本地 image ID 为 `sha256:9ac5c7a7cd0b0a1f53fa312d19cd055373524fb327bafde5238f027ed0c09035`，它不是 Harbor 发布后的 manifest digest。

| 新构建镜像的检查 | 结果 |
| --- | --- |
| `docker build --target ci` | 成功；构建不挂载 NPU 或宿主驱动 |
| Python 依赖逐包比较 | 129 个包与通过 L2 的容器完全一致，排除由 CI 源码安装的 `transformer_engine` |
| 默认策略与环境 | FlagOS 优先；未固化单后端限制或代理环境变量 |
| Python 构建辅助程序 | `python3-config --extension-suffix` 可用 |
| 关键包导入 | torch、torch-npu、FlagTree/Triton、原生 TE-NPU、ONNX/ONNX Runtime/ONNX Script、pytest 成功 |
| NPU 功能 | 单卡可见；原生 TE Linear、RMSNorm 的 BF16 前向、反向及梯度有限性检查通过 |

构建后没有重复执行全部 L2 测试；完整 L2 结果来自上述依赖逐项一致的原始容器，代码基线为 `e211f188`。新镜像的 `smoke.log`、`image-verification.json` 和 `build.log` 保存了独立检查证据。
