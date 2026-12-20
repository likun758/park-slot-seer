<div align="center">

# park-slot-seer

[![CI](https://github.com/likun758/park-slot-seer/actions/workflows/ci.yml/badge.svg)](https://github.com/likun758/park-slot-seer/actions/workflows/ci.yml)
[![Code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue)](LICENSE)
[![Data: CC BY-NC 4.0](https://img.shields.io/badge/data-CC%20BY--NC%204.0-lightgrey)](https://creativecommons.org/licenses/by-nc/4.0/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Base: Qwen3-VL-2B](https://img.shields.io/badge/base-Qwen3--VL--2B-7C3AED)](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-model-FFD21E)](https://huggingface.co/timek/park-slot-seer-qwen3vl-2b)
[![ModelScope](https://img.shields.io/badge/ModelScope-model-624AFF)](https://modelscope.cn/models/likun758/park-slot-seer-qwen3vl-2b)

[English](README_en.md) | 中文

</div>

基于 **Qwen3-VL-2B** 的停车场车位号识别与定位，面向各类停车场的寻车场景：输入一张停车场照片，模型输出画面中每个车位号的文本和边界框（坐标按 Qwen3-VL 的约定归一化到 0–1000），用于记录和查找停车位置。选用 2B 模型是为了便于端侧部署。

```json
[{"text_content": "G194", "bbox_2d": [477, 656, 623, 821]}, {"text_content": "G195", "bbox_2d": [610, 538, 682, 609]}]
```

<p align="center"><img src="docs/images/examples/annotated_test_0045.jpg" width="640"><br><sub>DPO 模型在测试图 test_0045 上的输出</sub></p>

本项目的重点是一套**可复现的后训练流程**，而不是模型结构：

1. **数据清洗**：用模型自己的错误定位标注问题，人工复核后修正；
2. **SFT**：分三个阶段，依次验证“解冻视觉编码器”和“修正训练标签”的作用；
3. **偏好优化**：对模型仍会答错的难样本做 DPO / KTO，让它在拿不准时宁可不答，也不报错误的编号。

当前发布的数据集共 3000 张照片，采集自地下停车场（训练 2500、测试 500，其中约 1/5 没有车位号），每个车位号标注了文本和边界框。仓库公开了全部代码、训练配置、每个阶段的预测结果、评测日志和人工修正记录；**所有发布的指标都可以在没有 GPU 的情况下复算**。

## 评测结果

测试集为 500 张图，使用修正后的标签（`test_correct`）。主指标是**最大框准确率**：面积最大的预测框，其文本是否正确。

| 模型 | 最大框准确率 | 端到端 F1 | 整图全对 |
|---|---|---|---|
| SFT，只训语言模型（`lm`） | 74.8 | 0.667 | 65.6 |
| SFT + 解冻视觉编码器（`enable_vit`） | 88.8 | **0.838** | **81.4** |
| SFT + 解冻视觉编码器 + 修正后训练标签（`enable_vit_correct`） | 88.4 | 0.822 | 80.6 |
| + DPO（`dpo`，发布的模型） | **89.2** | 0.829 | 80.6 |
| + KTO（`kto`） | **89.2** | 0.827 | 80.6 |
| Gemini-3-Flash-Preview（零样本） | 78.0 | 0.266 | 35.4 |
| Qwen3-VL-Plus（零样本） | 76.0 | 0.628 | 56.4 |
| Doubao-Seed-2.0-Lite（零样本） | 74.6 | 0.626 | 56.0 |

结论（相邻阶段之间都做了逐图配对的 McNemar 检验）：

- **唯一确定的提升来自解冻视觉编码器**：+14 pp，逐图看 79 张改对、9 张改错，p < 0.001。
- **之后各阶段之间的差异都不显著**。DPO 相对其基座改对 4 张、改错 0 张（p = 0.12），方向一致，但样本太少。DPO 只在最大框准确率上最高；端到端 F1 和整图全对率最高的是 `enable_vit`。
- **修正训练标签没有带来可测量的提升**。实验时记录的是 `enable_vit` 87.0 → `enable_vit_correct` 88.4，但前者用的是修正前的测试标签、后者用的是修正后的。换成同一套标签，两个模型是 88.8 对 88.4，提升全部来自测试标签的修正。
- **单次训练的波动不小**。每个模型只训练了一次；仅更换训练标签重训，就有 28 张图的结果发生翻转。
- **微调后的 2B 模型明显优于零样本商业模型**。比其中最好的 Gemini 高 11 pp；三个商业模型都不到 80%，也不足以承担自动标注，数据仍需人工标注和质检。

指标定义、完整表格和逐图分析见 [`eval/`](eval/README.md)。

## 开发流程

![核心流程](docs/images/pipeline.svg)

上图展开了完整流程：四列对应四个阶段目录（[`data/`](data/README.md)、[`sft/`](sft/README.md)、[`dpo/`](dpo/README.md)、[`eval/`](eval/README.md)，各步骤的细节见对应 README），从上到下是执行顺序。

整个流程是一次自迭代：每一步都由上一步暴露出的问题引出。

**① 只训语言模型，卡在 74%**。原始标注转为 ShareGPT 格式后做 LoRA SFT（`lm`），反复调参，最大框准确率始终在 74% 左右。原因是 LLaMA-Factory 默认冻结视觉编码器，而车位号常出现在远景、斜视角或地面喷涂上，通用的视觉特征不够用。

**② 解冻视觉编码器，+14 pp**。只解冻视觉编码器、projector 保持冻结（`enable_vit`），准确率升到 88.8，这是整个项目唯一显著的提升。

**③ 用模型自己的错误清洗标注**。测试集直接复核模型答错的图片。训练集不行：模型在训练集上已达 97.2%，连错误的标签也一起记住了。所以先对训练图做 crop 和透视增强（增强图只用来找错，不参与 SFT 训练），在模型没见过的变体上找出 673 个候选，人工复核后修正训练集 31 张、测试集 13 张，再用修正后的标签重训（`enable_vit_correct`）。

**④ 对难样本做偏好优化**。剩下的错误多来自远景、反光、喷涂磨损等难样本。对寻车来说，报出错误的车位号比不报更糟。用 `enable_vit_correct` 预测训练集及其增强数据，把最大框读错的样本作为难样本（`chosen` 为标注，`rejected` 为模型的错误回答），按约 1:3 混入简单样本，训练 `dpo` 和 `kto`，让模型拿不准时宁可不答。

## 经验沉淀

- **视觉部分怎么解冻因阶段而异**。SFT 时同时解冻视觉编码器和 projector 会训练不稳定、过拟合，只解冻编码器最好；DPO 时反过来，同时解冻 projector 略好。（[sft](sft/README.md#阶段-2-enable_vit解冻视觉编码器)、[dpo](dpo/README.md#训练参数)）
- **DPO 只训 1 个 epoch**。试过 1、2、3 个 epoch：epoch 越多，precision 越高、recall 越低，F1 反而下降。（[dpo](dpo/README.md#训练参数)）
- **难样本与简单样本约 1:3**。试过 1:5，以及 300–1000 条简单样本；crop 增强产生的难样本会导致掉点，不使用。（[dpo](dpo/README.md#难样本挖掘)）
- **增强只用几何变换**。crop 和透视变换有效；颜色变换、模糊、旋转都没有效果。（[data](data/README.md#3-数据增强augment_py)）
- **比较模型必须用同一套测试标签**。否则会把标签修正误当成模型提升，见上文 87.0 → 88.4 的例子。（[eval](eval/README.md#结论)）

前四条来自当时的调参，对比日志没有保留，仓库中只有最终配置的结果。

## 环境与依赖

- Python ≥ 3.12，使用 [uv](https://docs.astral.sh/uv/) 管理依赖。
- 复算指标只需 `uv sync`，可在任意平台运行；训练和部署需要 Linux 和 NVIDIA GPU（完整复现使用的是单张 96 GB 显卡）。
- 项目自带命令行工具 `pss`，`uv sync` 后安装在 `.venv` 中：用 `uv run pss ...` 运行，激活 `.venv` 后可以省略 `uv run`。各命令的说明见 [`pss` 命令](#pss-命令)。

按需安装的依赖组：

| 依赖组 | 内容 | 用途 |
|---|---|---|
| `download` | huggingface-hub、modelscope | 下载基座模型、数据集和发布的权重 |
| `train` | LLaMA-Factory 0.9.4、torch 2.8（包含 `download`） | 训练与合并 |
| `serve` | vLLM 0.11（仅 Linux） | 部署推理 |
| `augment` | albumentations、opencv | 数据增强 |
| `baseline` | openai、google-genai | 商业模型基线，API key 写在 `.env`（参考 `.env.example`） |

## 快速开始

### 复算全部指标（不需要 GPU）

```bash
uv sync
uv run pytest                                          # 校验所有发布的数字都能由发布的文件复算
uv run pss evaluate dpo/results/dpo/test_correct.json  # 复算单个模型的指标
uv run python eval/compare_stages.py                   # 生成跨阶段对比 eval/results/summary.md
```

### 用发布的模型推理（Linux + GPU）

```bash
uv sync --extra download --extra serve
bash data/download.sh                                  # 基座模型 + 数据集；从 Hugging Face 下载：bash data/download.sh hf
uv run pss serve timek/park-slot-seer-qwen3vl-2b       # 另开一个终端，启动 vLLM 服务
uv run pss predict --data data/parking/test_correct.json --output outputs/released/test_correct.json
```

### 完整复现（Linux + GPU）

```bash
uv sync --extra train --extra serve --extra augment
```

然后按 [`data/`](data/README.md) → [`sft/`](sft/README.md) → [`dpo/`](dpo/README.md) → [`eval/`](eval/README.md) 的顺序执行，每个目录的 README 都给出了该步骤的命令。以一个 SFT 阶段为例：

```bash
bash sft/train.sh enable_vit          # 训练 LoRA      → saves/enable_vit/
bash sft/export.sh enable_vit         # 合并            → saves/merged/enable_vit/
uv run pss serve saves/merged/enable_vit   # 另开一个终端，部署
bash sft/evaluate.sh enable_vit       # 预测与错误分析 → outputs/enable_vit/
```

在单张 96 GB 显卡上，每个 SFT 阶段约需 15–25 分钟，DPO 约 3 分钟。也可以跳过训练，直接下载发布的各阶段 LoRA（见 [`saves/`](saves/README.md)）。

## 项目结构

![项目架构](docs/images/architecture.svg)

阶段目录中的脚本调用 LLaMA-Factory 训练和合并模型，调用 [`pss`](#pss-命令) 部署和评测。数据、权重和运行结果放在不进 git 的运行时目录中。

```
park-slot-seer/
├── data/                 ① 数据：下载、格式转换、人工修正记录、数据增强
├── sft/                  ② SFT 三个阶段：配置、训练、评测、bad case 挖掘、参考结果
├── dpo/                  ③ DPO / KTO：难样本挖掘、偏好数据构建、训练、评测、参考结果
├── eval/                 ④ 跨阶段对比、商业模型基线、结论
├── src/park_slot_seer/   公共库与 pss 命令
├── tests/                指标、数据和图表的可复现性测试
├── docs/                 文档中的图（含生成脚本）、Hub 卡片
│
├── data/parking/         运行时：数据集，同时是 LLaMA-Factory 的 dataset_dir
├── pretrained/           运行时：基座模型 Qwen3-VL-2B-Instruct
├── saves/                运行时：各阶段 LoRA；saves/merged/ 下是合并后的完整模型
└── outputs/              运行时：自己复现得到的预测、指标和分析
```

运行时目录的内容不进 git，每个目录里有一份 README 说明其内容和来源。

**阶段名**依次为 `lm` → `enable_vit` → `enable_vit_correct` → `dpo` / `kto`，并贯穿所有路径：

| 用途 | 路径 |
|---|---|
| 训练配置 | `sft/configs/<阶段>.yaml`、`dpo/configs/<阶段>.yaml` |
| LoRA adapter | `saves/<阶段>/` |
| 合并后的模型 | `saves/merged/<阶段>/` |
| 参考结果（随仓库发布） | `sft/results/<阶段>/`、`dpo/results/<阶段>/` |
| 复现输出 | `outputs/<阶段>/` |

## `pss` 命令

`pss`（**P**ark **S**lot **S**eer）是本项目自带的命令行工具，代码在 [`src/park_slot_seer/`](src/park_slot_seer/README.md)。各阶段共用的部署、预测、评测和分析都由它完成，`sft/` 和 `dpo/` 中的脚本也调用它。

| 命令 | 作用 | 需要 GPU |
|---|---|---|
| `pss serve <模型>` | 用 vLLM 部署模型，提供 OpenAI 兼容的 API（端口 8000，模型名 `qwen3-2b`） | 是 |
| `pss predict --data ... --output ...` | 让已部署的模型预测一个标注文件，并打分 | 是（需先 `serve`） |
| `pss evaluate <预测文件>` | 对已保存的预测重新计算指标；`--gt` 可换一套标签打分 | 否 |
| `pss analyze badcases\|errors <预测文件>` | 导出待人工复核的 bad case 清单 / 按类型统计错误 | 否 |
| `pss visualize <预测文件>` | 把预测框和标注框画到图片上 | 否 |

各命令的参数见 `pss <命令> --help`。

## 数据与模型

| 内容 | ModelScope | Hugging Face |
|---|---|---|
| 数据集：3000 张图片、标注、人工修正、增强数据、DPO 偏好数据 | [likun758/park-slot-seer-data](https://modelscope.cn/datasets/likun758/park-slot-seer-data) | [timek/park-slot-seer-data](https://huggingface.co/datasets/timek/park-slot-seer-data) |
| 模型：DPO 阶段，已合并 | [likun758/park-slot-seer-qwen3vl-2b](https://modelscope.cn/models/likun758/park-slot-seer-qwen3vl-2b) | [timek/park-slot-seer-qwen3vl-2b](https://huggingface.co/timek/park-slot-seer-qwen3vl-2b) |
| 各阶段 LoRA adapter | [likun758/park-slot-seer-lora](https://modelscope.cn/models/likun758/park-slot-seer-lora) | [timek/park-slot-seer-lora](https://huggingface.co/timek/park-slot-seer-lora) |

## 引用与许可

如果本项目的代码、数据或模型对你有帮助，请按 [CITATION.cff](CITATION.cff) 引用。

| 内容 | 许可 |
|---|---|
| 代码 | [Apache-2.0](LICENSE) |
| 模型 | Apache-2.0，基于 [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)（Apache-2.0） |
| 数据集 | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)：署名，非商业使用 |

数据集中的图片未做匿名化，可能包含车牌、电话号码等信息，不得用于识别具体的个人或车辆。
