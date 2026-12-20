# park-slot-seer

[English](README_en.md) | 中文

用 **Qwen3-VL-2B** 在地库照片中识别车位号：输出每个车位号的文本和边界框，坐标按 Qwen3-VL 的约定归一化到 0–1000。

```json
[{"text_content": "G194", "bbox_2d": [477, 656, 623, 821]}, {"text_content": "G195", "bbox_2d": [610, 538, 682, 609]}]
```

<p align="center"><img src="docs/images/examples/annotated_test_0045.jpg" width="640"><br><sub>DPO 模型在 test_0045 上的输出</sub></p>

这个项目的重点不在模型结构，而在一套可复现的后训练流程：**用模型自己的错误反过来清洗标注 → SFT → 用难样本做 DPO/KTO**。仓库公开了全部代码、训练配置、每个阶段的预测结果、评测日志和人工修正记录，所有指标都可以离线复算。

## 结果

| 模型 | 最大框准确率 | 端到端 F1 | 整图全对 |
|---|---|---|---|
| SFT，只训语言模型（`lm`） | 74.8 | 0.667 | 65.6 |
| SFT + 解冻视觉编码器（`enable_vit`） | 88.8 | **0.838** | **81.4** |
| SFT + 解冻视觉编码器 + 修正后训练标签（`enable_vit_correct`） | 88.4 | 0.822 | 80.6 |
| + DPO（`dpo`，Hub 上发布的模型） | **89.2** | 0.829 | 80.6 |
| + KTO（`kto`） | **89.2** | 0.827 | 80.6 |
| Gemini-3-Flash-Preview（零样本） | 78.0 | 0.266 | 35.4 |
| Qwen3-VL-Plus（零样本） | 76.0 | 0.628 | 56.4 |

测试集为 500 张图，使用修正后的标签。主指标是**最大框准确率**：面积最大的预测框，其文本是否正确（各指标的定义见 [eval/](eval/README.md#评测指标)）。完整表格和分析见 [eval/](eval/README.md)，最重要的几点：

- **确定的提升只有一个：解冻视觉编码器**（+14 pp）。逐图对比，79 张改对、9 张改错，McNemar p < 0.001。
- **之后几个阶段之间的差距都不显著**。DPO 相对它的基座改对 4 张、改错 0 张（p = 0.12）：方向一致，但样本太少。DPO 只在最大框准确率上最高；端到端 F1 和整图全对率最高的是 `enable_vit`。
- **修正训练标签没有带来可测量的提升。**最初记录的“87.0 → 88.4”，全部来自测试标签被修正：同一套标签下，`enable_vit` 与 `enable_vit_correct` 是 88.8 对 88.4。
- 所有模型都只训练了一次。只换训练标签重训，就有 28 张图的结果翻转，单次训练本身的波动不小。

## 流水线

![核心流程](docs/images/pipeline.svg)

核心思路：先用模型自己的错误找出标注问题，人工修正后再训练；最后对模型仍会答错的难样本做偏好优化，让它在拿不准时宁可不答，也不要报错编号。从左到右四列对应四个阶段目录，从上到下是执行顺序。

## 项目架构

![项目架构](docs/images/architecture.svg)

阶段目录中的脚本调用 LLaMA-Factory 训练和合并模型，调用 `pss` 部署和评测。数据、权重和运行结果都放在不进 git 的运行时目录里，按“下载 → 训练 → 合并 → 预测”依次产生。也可以跳过训练，直接从 Hub 下载已发布的 LoRA 或最终模型。

| 目录 | 职责 | 文档 |
|---|---|---|
| [`data/`](data/) | 下载、格式转换、人工修正（44 条，带记录）、数据增强 | [data/README.md](data/README.md) |
| [`sft/`](sft/) | 三个 SFT 阶段的配置、训练、评测，以及用于清洗数据的 bad case 挖掘 | [sft/README.md](sft/README.md) |
| [`dpo/`](dpo/) | 难样本挖掘、偏好数据构建、DPO/KTO 的训练与评测 | [dpo/README.md](dpo/README.md) |
| [`eval/`](eval/) | 跨阶段对比、商业模型基线、结论 | [eval/README.md](eval/README.md) |
| [`src/park_slot_seer/`](src/park_slot_seer/README.md) | 公共库与 [`pss` 命令](#pss-命令)：部署、预测、评测、分析、可视化 | `pss --help` |

运行时目录（内容不进 git，目录本身和说明文件会提交）：

| 目录 | 内容 | 来源 |
|---|---|---|
| [`data/parking/`](data/parking/) | 数据集，同时是 LLaMA-Factory 的 `dataset_dir` | `bash data/download.sh` |
| [`pretrained/`](pretrained/) | 基座模型 Qwen3-VL-2B-Instruct | `bash data/download.sh` |
| [`saves/`](saves/) | 各阶段 LoRA adapter；[`saves/merged/`](saves/merged/) 下是合并后的完整模型 | `train.sh` / `export.sh` |
| [`outputs/`](outputs/) | 复现运行的预测、指标和分析 | `evaluate.sh`、`mine_*.sh` 等 |

阶段名：`lm` → `enable_vit` → `enable_vit_correct` → `dpo` / `kto`。同一个阶段名贯穿配置（`<dir>/configs/<阶段>.yaml`）、LoRA（`saves/<阶段>/`）、合并模型（`saves/merged/<阶段>/`）、参考结果（`<dir>/results/<阶段>/`）和复现输出（`outputs/<阶段>/`）。

## `pss` 命令

`pss`（**P**ark **S**lot **S**eer）是本项目自带的命令行工具，代码在 [`src/park_slot_seer/`](src/park_slot_seer/README.md)。各阶段共用的部署、预测、评测和分析都由它完成，`sft/`、`dpo/` 中的脚本也是调用它。

| 命令 | 作用 | 需要 GPU |
|---|---|---|
| `pss serve <模型>` | 用 vLLM 部署模型，提供 OpenAI 兼容的 API（`:8000`，模型名 `qwen3-2b`） | 是 |
| `pss predict --data ... --output ...` | 让已部署的模型预测一个标注文件，并打分 | 是（先 `serve`） |
| `pss evaluate <预测文件>` | 对已保存的预测重新计算指标；`--gt` 换一套标签打分 | 否 |
| `pss analyze badcases\|errors <预测文件>` | 导出待人工复核的 bad case 清单 / 统计错误类型 | 否 |
| `pss visualize <预测文件>` | 把预测框和标注画到图片上 | 否 |

`uv sync` 后，`pss` 安装在项目的 `.venv` 中：用 `uv run pss ...` 运行；激活 `.venv` 后可以直接写 `pss ...`，各 README 中两种写法等价。每个命令的参数见 `pss <命令> --help`。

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
| 数据集（3000 张图片 + 标注 + 增强 + DPO 数据，CC BY-NC 4.0） | [likun758/park-slot-seer-data](https://modelscope.cn/datasets/likun758/park-slot-seer-data) | [timek/park-slot-seer-data](https://huggingface.co/datasets/timek/park-slot-seer-data) |
| 模型（DPO，已合并） | [likun758/park-slot-seer-qwen3vl-2b](https://modelscope.cn/models/likun758/park-slot-seer-qwen3vl-2b) | [timek/park-slot-seer-qwen3vl-2b](https://huggingface.co/timek/park-slot-seer-qwen3vl-2b) |
| 各阶段 LoRA | [likun758/park-slot-seer-lora](https://modelscope.cn/models/likun758/park-slot-seer-lora) | [timek/park-slot-seer-lora](https://huggingface.co/timek/park-slot-seer-lora) |

## 环境

Python ≥ 3.12，使用 [uv](https://docs.astral.sh/uv/) 管理依赖。可选依赖组：

| 依赖组 | 内容 | 用途 |
|---|---|---|
| `train` | LLaMA-Factory 0.9.4、torch 2.8 | 训练 |
| `serve` | vLLM 0.11，仅 Linux | 部署推理 |
| `augment` | albumentations、opencv | 数据增强 |
| `baseline` | openai、google-genai | 商业模型基线 |

## 引用与许可

引用信息见 [CITATION.cff](CITATION.cff)。代码以 [Apache-2.0](LICENSE) 协议发布；模型基于 [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)（Apache-2.0）。数据集以 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 协议发布：可以在署名的前提下用于非商业用途；图片未做匿名化，不得用于识别具体的个人或车辆。
