# DeepSeek-V4.1-Flash 8 KiB Layer-8 Weight Fix (`deepseek-v41-flash-sink-fix`)

针对 **DeepSeek-V4.1-Flash（1214 / 1017）** 在极短裸输入（≤128 tokens）下偶发错接乱词（如 `How canImage you today?`、`How can物业`、`1 2 3 English 4`）的**完整 40 层因果机理分析**与**零代码改动 8 KiB 权重修复方案**。

> 📖 **完整原理解析与可视化图文博客**：见 [`BLOG.md`](BLOG.md)

---

## 核心特性

- **零推理代码侵入、零延迟损耗**：仅修改单个 safetensors 分片（`model-00011-of-00048.safetensors`）中原生 FP32 门控权重 `layers.8.hc_attn_fn[6]` 的 **2,048 个坐标（8 KiB）**，vLLM / SGLang / llama.cpp / Ollama / CUDA / Ascend 全平台直接加载生效。
- **单分片硬链接无损修补 + 全分片逐字节校验**：纯 Python 3 标准库实现（零第三方依赖），对只读原权重建立硬链接，仅复制并修改第 11 号分片，校验该分片 7,431,657,144 字节中目标行外 100% 逐比特一致。
- **跨版本兼容（1017 & 1214）**：同一份 `patches/joint_2048_35_a5.0.raw` 补丁同时修复 1214 与 1017 两个版本。
- **全量精度与分布验证**：
  - 官方 **GSM8K 全集 1,319 题**（`reasoning_effort=max, T=1.0, top_p=0.95, max_tokens=4096`）：**`1,273 / 1,319 = 96.51%`**（自然结束 **`97.62%`**），全量 628,044 输出 token 零错接污染；
  - 96 题高温压力问候错接率：**`62/96 → 1/96`**（非思考 `0/48`）；1017 **`51/96 → 0/96`**；
  - 从 1 数到 20：`0/25 → 25/25`；固定口令 `DESKTOP_ROUTING_OK`：`0/20 → 20/20`；JSON 补全：`0/4 → 4/4`；128-token 滑窗边界：`23/42 → 42/42`；
  - 短系统指令冲突服从率：**`21/32 → 28/32`**（无需任何指令微调）；
  - 长文盲测全词表（129,280 词）平均 KL 散度：**`0.009–0.014` nat**（`0/6` 翻词），`<bos>` 第 2455 维激活保持 `225,280.0` 逐比特不变。

---

## 快速上手（3 步完成单分片修补）

```bash
git clone https://github.com/colorful-lollipop/deepseek-v41-flash-sink-fix.git
cd deepseek-v41-flash-sink-fix

# 校验补丁文件 SHA256
sha256sum -c patches/SHA256SUMS

# 生成独立修补权重目录（只复制并修补第 11 号分片，其余 47 个分片硬链接，不改动源目录）
python3 scripts/patch_l8_sink_gate.py \
  --src /path/to/DeepSeek-V4.1-Flash-1214 \
  --dst /path/to/DeepSeek-V4.1-Flash-1214-patched \
  --delta patches/joint_2048_35_a5.0.raw \
  --delta-sha256 159aa81916ae6c2668c725b583f8fb8e35068c5e9098ccb7f02937120a19ca73
```

随后按原有方式用 vLLM / SGLang / llama.cpp 等启动 `/path/to/DeepSeek-V4.1-Flash-1214-patched` 即可。

### 可选：对冷启动后的 OpenAI 兼容端点执行回归验收

```bash
# 运行短文本错接 + 128 滑窗边界 + 96 题高温压力 + 32 题短系统指令 + 40 题回归验收
BASE_URL=http://127.0.0.1:8000 python3 scripts/verify_endpoint.py

# 运行全量 GSM8K 1,319 题思考模式评测
python3 scripts/eval_gsm8k.py \
  --base-url http://127.0.0.1:8000 \
  --dataset /path/to/gsm8k-test.jsonl \
  --out gsm8k_eval_out.jsonl
```

---

## 可选补丁向量清单（`patches/`）

所有补丁文件均为 `81,920` 字节的小端序 FP32 向量（长度 `20,480`，其中仅 `2,048` 个坐标非零，其余为 `0.0`，实际修改有效参数量 **8 KiB**）：

| 文件 | 适用版本 | 特点 | SHA256 |
|---|---|---|---|
| `patches/joint_2048_35_a5.0.raw` | **1214 + 1017（推荐）** | 冷启动与 GSM8K 1,319 题全量验证版本；双版高余量 | `159aa81916ae6c2668c725b583f8fb8e35068c5e9098ccb7f02937120a19ca73` |
| `patches/joint_2048_30_a3.0.raw` | 1214 + 1017 | 更低范数预算（30%），1017 盲测 `0/48` 零翻词、长文 KL `0.0091` | `e90d8c26cdc76bbdef19721ac7ca684c4aa065c15790ef05511dcd0075eb170a` |
| `patches/p28_2048_35_a5.0.raw` | 1214 专用（可零样本迁 1017） | 1214 盲测 48 题 KL `0.0534`（长文 `0.0136`），40 题回归 `39/40` | `060e9d8bc197adbc4d4d75e937ee472e28e322036f112f0417d2d5532dc1eecf` |

---

## 仓库目录结构

```text
├── BLOG.md                         # 完整原理解析与修复实测中文博客
├── patches/                        # 8 KiB 稀疏 FP32 补丁向量与 SHA256SUMS
├── figures/                        # 实测截图与数据驱动中文 SVG 配图
├── scripts/
│   ├── patch_l8_sink_gate.py       # 纯 Python 3 标准库单分片修补与逐字节校验工具
│   ├── verify_endpoint.py          # 冷启动端到端回归验证套件
│   ├── eval_gsm8k.py               # 官方 GSM8K 1,319 题思考模式评测脚本
│   ├── make_figures.py             # 基于 evidence/ 数据复现全部中文 SVG 图表
│   └── experiments/                # 40 层因果探针、消融验证与受保护对偶求解研究脚本
└── evidence/                       # 40 层探针数据、冷启动回执与 GSM8K 1,319 题评测日志
```

---

## 许可协议

本项目代码、分析脚本及补丁向量以 [MIT License](LICENSE) 开源。DeepSeek-V4.1-Flash 模型权重本身遵循其官方许可协议，本仓库不包含任何原始模型权重。
