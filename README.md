# DeepSeek-V4.1-Flash 8 KiB Layer-8 Weight Patch (`deepseek-v41-flash-sink-fix`)

针对 **DeepSeek-V4.1-Flash（1214 / 1017）** 在无 System Prompt 的极短裸输入（≤128 tokens）下偶发错接乱词问题的**零代码改动 8 KiB 权重补丁与单分片修补工具**。

- **零推理代码修改、零延迟开销**：仅修改 `model-00011-of-00048.safetensors` 中原生 FP32 权重 `layers.8.hc_attn_fn[6]` 的 2,048 个坐标（8 KiB），vLLM / SGLang / llama.cpp / Ollama / CUDA / Ascend 全平台直接加载即生效。
- **不改写原权重目录**：纯 Python 3 标准库实现（零第三方依赖），其余 47 个未改动分片自动硬链接，仅复制并修补第 11 号分片。
- **同时兼容 1214 与 1017 版本**。

## 使用方法

```bash
git clone https://github.com/colorful-lollipop/deepseek-v41-flash-sink-fix.git
cd deepseek-v41-flash-sink-fix

# 校验补丁文件 SHA256
sha256sum -c patches/SHA256SUMS

# 生成独立修补权重目录（不修改原始权重）
python3 scripts/patch_l8_sink_gate.py \
  --src /path/to/DeepSeek-V4.1-Flash-1214 \
  --dst /path/to/DeepSeek-V4.1-Flash-1214-patched \
  --delta patches/joint_2048_35_a5.0.raw \
  --delta-sha256 159aa81916ae6c2668c725b583f8fb8e35068c5e9098ccb7f02937120a19ca73
```

随后按原有启动方式加载 `/path/to/DeepSeek-V4.1-Flash-1214-patched` 即可。

## 仓库文件

```text
├── README.md
├── LICENSE
├── patches/
│   ├── joint_2048_35_a5.0.raw      # 8 KiB 跨版本稀疏 FP32 补丁向量（1214 / 1017 通用）
│   └── SHA256SUMS
└── scripts/
    └── patch_l8_sink_gate.py       # 纯 Python 3 标准库单分片修补脚本
```

## 许可协议

本仓库代码与补丁向量以 [MIT License](LICENSE) 开源，不包含任何原始模型权重。
