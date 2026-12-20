# park-slot-seer

[English](README_en.md) | 中文

用 **Qwen3-VL-2B** 在地库照片中识别车位号：输出每个车位号的文本和边界框，坐标按 Qwen3-VL 的约定归一化到 0–1000。

```json
[{"text_content": "G194", "bbox_2d": [477, 656, 623, 821]}, {"text_content": "G195", "bbox_2d": [610, 538, 682, 609]}]
```

<p align="center"><img src="docs/images/examples/annotated_test_0045.jpg" width="640"><br><sub>DPO 模型在 test_0045 上的输出</sub></p>

这个项目的重点不在模型结构，而在一套可复现的后训练流程：**用模型自己的错误反过来清洗标注 → SFT → 用难样本做 DPO/KTO**。仓库公开了全部代码、训练配置、每个阶段的预测结果、评测日志和人工修正记录，所有指标都可以离线复算。

## 结果

| 模型 | 最大框准确率 | 端到端 F1 |
|---|---|---|
| SFT，只训语言模型 | 74.8 | 0.667 |
| SFT + 解冻视觉编码器 | 88.8 | 0.838 |
| SFT + 解冻视觉编码器 + 修正后训练标签 | 88.4 | 0.822 |
| **+ DPO** ⭐ | **89.2** | 0.829 |
| Gemini-3-Flash-Preview（零样本） | 78.0 | 0.266 |
| Qwen3-VL-Plus（零样本） | 76.0 | 0.628 |

测试集为 500 张图，使用修正后的标签。主指标是**最大框准确率**：面积最大的预测框，其文本是否正确。完整表格和结论见 [eval/](eval/README.md)，其中最重要的三点：

- 最大的收益来自**解冻视觉编码器**（+14 pp）。
- 后面几个阶段之间的差距在噪声范围内（±1.4 pp）。
- 修正后的准确率提升，有一部分来自测试标签本身被修正。

## 流水线

```
 ① data/                        ② sft/                              ③ dpo/                     ④ eval/
 原始标注 ─ prepare_sft ─► lm ─► enable_vit ─┬─► mine_badcases ─┐
                                             │   人工复核        │
             apply_corrections ◄─────────────┼── corrections/ ◄─┘
                     │                       │
                     └──────────────► enable_vit_correct ─► mine_hardcases ─► build_dpo_data ─► dpo / kto ─► compare_stages
```

| 目录 | 职责 | 文档 |
|---|---|---|
| [`data/`](data/) | 下载、格式转换、人工修正（44 条，带记录）、数据增强 | [data/README.md](data/README.md) |
| [`sft/`](sft/) | 三个 SFT 阶段的配置、训练、评测，以及用于清洗数据的 bad case 挖掘 | [sft/README.md](sft/README.md) |
| [`dpo/`](dpo/) | 难样本挖掘、偏好数据构建、DPO/KTO 的训练与评测 | [dpo/README.md](dpo/README.md) |
| [`eval/`](eval/) | 跨阶段对比、商业模型基线、结论 | [eval/README.md](eval/README.md) |
| [`src/park_slot_seer/`](src/park_slot_seer/) | 公共库与 `pss` 命令：部署、预测、评测、分析、可视化 | `pss --help` |

运行时目录（内容不进 git，目录本身和说明文件会提交）：

| 目录 | 内容 | 来源 |
|---|---|---|
| [`data/parking/`](data/parking/) | 数据集，同时是 LLaMA-Factory 的 `dataset_dir` | `bash data/download.sh` |
| [`pretrained/`](pretrained/) | 基座模型 Qwen3-VL-2B-Instruct | `bash data/download.sh` |
| [`saves/`](saves/) | 各阶段 LoRA adapter；[`saves/merged/`](saves/merged/) 下是合并后的完整模型 | `train.sh` / `export.sh` |
| [`outputs/`](outputs/) | 复现运行的预测、指标和分析 | `evaluate.sh`、`mine_*.sh` 等 |

阶段名沿用原项目：`lm` → `enable_vit` → `enable_vit_correct` → `dpo` / `kto`。同一个阶段名贯穿配置（`<dir>/configs/<阶段>.yaml`）、LoRA（`saves/<阶段>/`）、合并模型（`saves/merged/<阶段>/`）、参考结果（`<dir>/results/<阶段>/`）和复现输出（`outputs/<阶段>/`）。

## 快速开始

**不需要 GPU：复算全部指标**

```bash
uv sync
uv run pytest                                        # 检查所有发布的数字都能从发布的文件复算
uv run pss evaluate dpo/results/dpo/test_correct.json
uv run python eval/compare_stages.py
```

**用发布的模型推理**（Linux + GPU）

```bash
uv sync --extra serve --extra train
bash data/download.sh                                # 基座模型 + 数据集（或 bash data/download.sh hf）
uv run pss serve timek/park-slot-seer-qwen3vl-2b     # 另开一个终端
uv run pss predict --data data/parking/test_correct.json --output outputs/released/test_correct.json
```

**完整复现**：按 ① → ④ 的顺序阅读各目录的 README，每一步都只需一条命令。单张 96 GB 显卡上，SFT 每个阶段 15–25 分钟，DPO 约 3 分钟。

## 数据与模型

| | ModelScope | Hugging Face |
|---|---|---|
| 数据集（3000 张图片 + 标注 + 增强 + DPO 数据） | [likun758/park-slot-seer-data](https://modelscope.cn/datasets/likun758/park-slot-seer-data) | [timek/park-slot-seer-data](https://huggingface.co/datasets/timek/park-slot-seer-data) |
| 模型（DPO，已合并） | [likun758/park-slot-seer-qwen3vl-2b](https://modelscope.cn/models/likun758/park-slot-seer-qwen3vl-2b) | [timek/park-slot-seer-qwen3vl-2b](https://huggingface.co/timek/park-slot-seer-qwen3vl-2b) |
| 各阶段 LoRA | [likun758/park-slot-seer-lora](https://modelscope.cn/models/likun758/park-slot-seer-lora) | [timek/park-slot-seer-lora](https://huggingface.co/timek/park-slot-seer-lora) |

> ⚠️ 实验完成后，增强图片被重新生成过，发布版 `train_dpo.json` 中有 140/567 对与图片对不上。详见 [data/README.md](data/README.md#已知问题)。

## 环境

Python ≥ 3.12，使用 [uv](https://docs.astral.sh/uv/) 管理依赖。可选依赖组：

| 依赖组 | 内容 | 用途 |
|---|---|---|
| `train` | LLaMA-Factory 0.9.4、torch 2.8 | 训练 |
| `serve` | vLLM 0.11，仅 Linux | 部署推理 |
| `augment` | albumentations、opencv | 数据增强 |
| `baseline` | openai、google-genai | 商业模型基线 |

## 引用与许可

引用信息见 [CITATION.cff](CITATION.cff)。代码以 [Apache-2.0](LICENSE) 协议发布；模型基于 [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)（Apache-2.0）。数据集的许可由作者另行确定。
