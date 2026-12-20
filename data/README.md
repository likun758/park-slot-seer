# ① 数据

本目录负责数据从哪里来、长什么样、经过了哪些处理和修正。数据集本身托管在 ModelScope 和 Hugging Face 上，下载后放在 `data/parking/`（已加入 gitignore），它同时就是 LLaMA-Factory 的 `dataset_dir`。

| 文件 | 作用 |
|---|---|
| `download.sh` | 下载基座模型到 `pretrained/`，下载数据集到 `data/parking/` |
| `dataset_info.json` | LLaMA-Factory 数据集注册表（以 git 中这份为准，`download.sh` 会把它复制进数据目录） |
| `prepare_sft.py` | 原始标注 → ShareGPT 训练格式 |
| `apply_corrections.py` + `corrections/` | 把 44 条人工修正应用到标签上，得到 `*_correct.json` |
| `augment_crop.py` / `augment_perspective.py` | crop 和透视增强：不参与 SFT，用于探测模型；挖掘出的样本会进入 DPO 数据 |

## 数据集

| 划分 | 图片 | 无车位号的图片 | 车位号数（修正后） |
|---|---|---|---|
| train | 2,500 | 501 | 2,742 |
| test | 500 | 101 | 550 |

图片已缩放到 952×532（原图最大 4608×2592），采集自地库，覆盖前视、侧视、远景、近景，以及车位有车和无车等情况。**图片没有做匿名化处理**：车牌、电话号码和商场标识都清晰可见。

```
data/parking/
├── train_images/  test_images/                 # 原图
├── train_labels_with_bbox.json  test_labels_with_bbox.json     # 原始标注
├── train_sft.json  test.json                   # prepare_sft.py 的输出
├── train_sft_correct.json  test_correct.json   # apply_corrections.py 的输出（训练与主评测都用它们）
├── train_images_{cut,perspective}{,_correct}/ + train_sft_{cut,perspective}{,_correct}.json   # 增强数据
├── train_dpo.json                              # 偏好数据，见 dpo/
└── dataset_info.json
```

## 处理流程

```bash
bash data/download.sh                     # 或者 bash data/download.sh hf
uv run python data/prepare_sft.py         # 原始标注 → train_sft.json / test.json
uv run python data/apply_corrections.py   # + corrections → train_sft_correct.json / test_correct.json
```

下载的数据集里已经包含了这两步的输出。重新运行一遍可以验证它们是怎么来的：`PSS_DATA_DIR=data/parking uv run pytest tests/test_data.py` 会检查输出与发布版逐字一致。

### 1. 格式转换（`prepare_sft.py`）

原始标注示例：

```json
{"raw_img": "前进路线/前视角/带车位号/远景/有车车位/IMG0717_084321.jpg",
 "answer": [{"label": "0-2570", "type": "3", "有无车辆": "有",
             "bbox": {"xmin": 561.75, "ymin": 718.56, "xmax": 666.73, "ymax": 801.40}}],
 "original_size": {"width": 4608, "height": 2592},
 "new_img": "train_images/train_0000.jpg"}
```

- `raw_img` 是采集时的分类路径：行驶路线 / 视角 / 是否带车位号 / 远景或近景 / 车位是否有车。
- `bbox` 已经归一化到 0–1000，转换时取整。
- `label` 为 `无` 的框没有可读的编号，转换时丢弃。

转换后的 ShareGPT 格式（图片路径相对于 `data/parking/`）：

```json
{"conversations": [{"from": "human", "value": "<image>你是一个专业的车位号识别助手。……"},
                   {"from": "gpt", "value": "[{\"text_content\": \"0-2570\", \"bbox_2d\": [562, 719, 667, 801]}]"}],
 "images": ["train_images/train_0000.jpg"]}
```

没有车位号的图片，答案为 `"[]"`。

### 2. 人工修正（`corrections/`）

修正不是凭空做的，而是用模型自己的错误来定位可疑标注：

- **测试集**：复核 enable_vit 模型在测试集上的 bad case（[`sft/results/enable_vit/test_badcases.json`](../sft/results/enable_vit/test_badcases.json)）。
- **训练集**：模型已经记住了训练图片（训练集准确率 97.2%），直接预测几乎找不到错误。所以先用 crop 和透视变换生成模型没见过的变体，再复核预测出错的样本（[`sft/mine_badcases.sh`](../sft/mine_badcases.sh)，共 673 个候选，对应 477 张原图）。过程见 [`sft/README.md`](../sft/README.md#用这个模型反过来清洗数据)。

每个候选会归为以下三类之一：标注确实错了（修正）、漏标（补上）、本身就很难识别（保留为难样本）。最终确认的修正如下：

| | 补漏标 `add_missing` | 改文本 `fix_text` | 合计 |
|---|---|---|---|
| train | 30 | 1 | 31 |
| test | 7 | 6 | 13 |

每条修正记录包含图片、修改前的标签、修改后的标签和类型。应用前会核对当前标签是否与 `before` 一致，不一致则报错，避免修正被静默地应用到错误的数据上。新增修正只需往 JSON 里追加记录，再运行 `apply_corrections.py`。

### 3. 数据增强（`augment_*.py`）

| 增强 | 结论 | 规则 |
|---|---|---|
| crop | 采用 | 单框时保证车位号完整落在裁剪窗口内；多框时随机裁剪 60–90%，可见度低于 95% 的框丢弃 |
| 透视变换 | 采用 | scale 0.05–0.1；只有一个框时必须完整可见；多个框时，可见度低于 99% 的框会被删除；保留的框不能贴边，否则重试 |
| 颜色、模糊、旋转 | 放弃 | 效果不好 |

`--source train_sft` 生成第一轮增强，用于找错误标注；`--source train_sft_correct` 生成第二轮增强，用于挖掘难样本。两个脚本都固定了随机种子（默认 42），同一种子会生成完全相同的图片和标签。

## 已知问题

![时间线](../docs/images/timeline.svg)

1. **增强数据被覆盖**：所有实验在 2026-04-30 完成，但 4 个增强目录及其 JSON 在 2026-10-31 被重新生成，当时没有固定种子。现存增强数据本身是一致的，但它不是 `sft/results/enable_vit/mining/` 和 `dpo/results/mining/` 中那些预测所用的版本。受此影响，`train_dpo.json` 中有 **140/567 对**与图片对不上，重建方法见 [`dpo/results/mining/NOTE.md`](../dpo/results/mining/NOTE.md)。
2. **DPO 数据的过滤条件写反**：构建偏好数据时，本应排除“增强删掉了一个仍然可见的车位”的样本，实际却只保留了这类样本，140 对全部受影响（与第 1 条是同一批）。详见 [`dpo/README.md`](../dpo/README.md#发布版-train_dpojson-的已知问题)。
3. 实验时使用的 `train_sft_perspective_correct.json` 是从修正**前**的标签生成的（只影响 2 对 DPO 数据）。现在的 `augment_perspective.py --source train_sft_correct` 已修复这个问题。
4. `train_labels_with_bbox.json` 中 `train_2025.jpg` 的路径原本拼写为 `traini_2025.jpg`，发布版已修正。
