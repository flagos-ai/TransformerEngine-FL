# TransformerEngine-FL

TransformerEngine-FL 是 [TransformerEngine](https://github.com/NVIDIA/TransformerEngine) 的 Fork，基于 [FlagOS](https://github.com/flagos-ai) 统一 AI 系统软件栈，通过 OpRegistry / Policy / OpManager 三层插件架构支持多款国产 AI 芯片。

## 国产芯片支持

TransformerEngine-FL 通过 `transformer_engine/plugin/core/backends/vendor/` 插件层支持以下国产 AI 芯片：

| 厂商 | 芯片系列 | Backend 名称 | 状态 |
|------|---------|-------------|------|
| 华为 | 昇腾 NPU | `npu` | ✅ 已支持 |
| 摩尔线程 | MUSA GPU | `musa` | ✅ 已支持 |
| 昆仑芯（百度） | 昆仑 XPU | `kunlunxin` | ✅ 已支持 |
| 燧原科技 | Enflame GCU | `enflame` | ✅ 已支持 |
| 沐曦集成电路 | MetaX GPU | `metax` | ✅ 已支持 |
| 璧仞科技 | Biren SUPA | `biren` | ✅ 已支持 |
| 海光信息 | 深算系列 DCU | `hygon` | ✅ 已支持 |
| 天数智芯 | BI 系列 GPU | `iluvatar` | ✅ 已支持 |
| 清微智能 | 清微芯片 | `tsingmicro` | ⚠️ 在建 |

详见 [CHIPS.md](CHIPS.md) 获取跨仓库支持对比表。

## 插件架构

```
transformer_engine/plugin/
├── core/
│   ├── registry.py        # OpRegistry：算子注册
│   ├── policy.py          # Policy：调度策略
│   ├── manager.py         # OpManager：统一管理入口
│   └── backends/
│       ├── flagos.py      # FlagOS 跨芯片统一调度层
│       ├── vendor/        # 各芯片 Backend 实现
│       │   ├── npu/
│       │   ├── musa/
│       │   ├── kunlunxin/
│       │   ├── enflame/
│       │   ├── metax/
│       │   ├── biren/
│       │   ├── hygon/
│       │   ├── iluvatar/
│       │   └── tsingmicro/
│       └── cuda/          # CUDA 参考实现
```

## 相关链接

- [FlagOS](https://github.com/flagos-ai)
- [Megatron-LM-FL](../Megatron-LM-FL)（配套训练框架）
- [CHIPS.md](CHIPS.md)（跨仓库芯片支持对比）
