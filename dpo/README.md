# ③ DPO / KTO

**目标**：对难样本，输出错误编号的后果比不输出更严重。所以要让模型在拿不准时不输出，而不是输出错误的编号。基座是 SFT 阶段 3（`enable_vit_correct`）合并后的模型。

| 阶段 | 配置 | 最大框准确率（`test_correct`） | 无中生有 | 漏检 | bad case |
|---|---|---|---|---|---|
| 基座 `enable_vit_correct` | — | 88.4 | 23 | 26 | 54 |
| `dpo` | [`configs/dpo.yaml`](configs/dpo.yaml) | **89.2** | 19 | 31 | 50 |
| `kto` | [`configs/kto.yaml`](configs/kto.yaml) | **89.2** | 18 | 32 | 50 |

后三列来自 `results/<阶段>/test_correct_errors.json` 和 `test_correct_badcases.json`。

**怎么理解这个结果**

- 逐图对比：DPO 相对基座改对 4 张、改错 0 张；KTO 改对 5 张、改错 1 张（McNemar p = 0.12 和 0.22，见 [`eval/`](../eval/README.md#逐图配对比较)）。方向一致，但不显著。
- 改对的 4 张里，有 2 张是去掉了多报的框（`test_0166` 多报的 `544`，`test_0404` 把“19号馆”当成车位号）。
- 无中生有减少、漏检增加，看起来像是“用不输出替代输出错误”。但**发布版偏好数据里有 140 对本身就在教模型少报车位**（见[下文](#发布版-train_dpojson-的已知问题)），所以漏检的增加不能全部归因于 DPO 的目标。DPO 新增的 7 个漏检中有 2 个贴着图片边缘；整个测试集里贴边的车位约占 13%。样本太少，无法下结论。

## 运行

```bash
# 1. 挖掘难样本：用基座模型预测修正后的训练集及其增强数据
uv run python data/augment_crop.py --source train_sft_correct
uv run python data/augment_perspective.py --source train_sft_correct
pss serve saves/merged/enable_vit_correct      # 另开一个终端
bash dpo/mine_hardcases.sh                     # → outputs/dpo/mining/

# 2. 构建偏好数据
uv run python dpo/build_dpo_data.py            # → data/parking/train_dpo.json（复现发布版；修正后的规则见下文）

# 3. 训练、合并、评测（kto 同理）
bash dpo/train.sh dpo && bash dpo/export.sh dpo
pss serve saves/merged/dpo                     # 另开一个终端
bash dpo/evaluate.sh dpo                       # → outputs/dpo/
```

## 难样本挖掘

基座模型在修正后训练数据上的表现：

| 数据 | 最大框准确率 |
|---|---|
| 修正后训练集 | 98.4 |
| crop 增强 | 84.9 |
| 透视增强 | 91.8 |

参考预测在 `results/mining/`。

![DPO 偏好数据的构建](../docs/images/dpo_data.svg)

[`build_dpo_data.py`](build_dpo_data.py) 的规则如下：

- **难样本**：面积最大的框读错的图片。`chosen` 是标注，`rejected` 是模型的错误回答。
  - 只从修正后训练集原图和透视增强中取。crop 产生的难样本在实验中会导致掉点，所以不使用。†
  - 每张原图只用一次，按 4 位图片编号去重。
- **简单样本**：从最大框预测正确的样本中随机抽 500 条（seed 42），去掉两边都为空的。`rejected` 是模型自己的回答，412 对里有 387 对和 `chosen` 的车位号完全相同，只差框的坐标，所以它们主要是把框往标注的位置拉。
- **增强样本的过滤**（`--augment-filter`）：增强时，被图片边缘切掉一部分的车位会从标注中删除，但模型仍可能读出来。这样的样本“预测的车位比标注多”，标注本身少了一个车位，不应该进入偏好数据。
  - `released`（默认）：复现发布版。实际运行的条件**写反了**：在增强图上**只保留**预测比标注多的样本。
  - `intended`：只保留预测不多于标注的样本，这是本来的意图。

| | `released`（发布版） | `intended`（修正后） |
|---|---|---|
| 难样本：原图 + 透视 | 37 + 118 = **155** | 37 + 49 = **86** |
| 简单样本：原图 + 透视 + crop | 390 + 14 + 8 = **412** | 167 + 119 + 97 = **383** |
| 合计 | 567（难:简单 ≈ 1:2.7） | 469（≈ 1:4.5） |

调参时的经验是难:简单 ≈ 1:3 最好，试过 1:5，以及 300、500、800、1000 条简单样本。† 按发布版的规则，抽 500 条再去掉 88 条空样本后，实际是 1:2.7。用 `intended` 规则时，如果要保持 1:3，可以用 `--num-easy 330` 左右。

## 训练参数

| 参数 | DPO | KTO | 说明 |
|---|---|---|---|
| `pref_loss` | sigmoid | kto_pair | |
| `pref_ftx` | 0.2 | 0.2 | 混入 SFT loss，提升训练稳定性 |
| `pref_beta` | 0.1 | 0.1 | 约束模型不要偏离参考模型太远 |
| `dpo_label_smoothing` | 0.01 | — | 标签可能有噪声，不完全相信 `chosen` |
| `learning_rate` / epoch | 5e-6 / 1 | 同左 | † 试过 1、2、3 个 epoch：epoch 越多，precision 越高但 recall 越低，F1 反而下降 |
| 视觉部分 | ViT 和 projector 都解冻 | 同左 | † 与 SFT 阶段相反，这里同时解冻 projector 略好 |

一次训练 72 步，约 3 分钟（单卡）。† 表示调参经验，当时的对比日志没有保留。DPO 并非一开始就比 SFT 好，上表的参数是反复调整后的结果。

## 发布版 `train_dpo.json` 的已知问题

**1. 增强样本的过滤条件写反了。**发布版 567 对中，来自增强图的 140 对（118 条难样本、22 条简单样本）全部是“预测的车位比标注多”。在 118 条透视难样本里：

- 109 条，标注里的车位模型全部读对了，只是多读出一个；
- 106 条，模型面积最大的框贴着图片边缘。

也就是说，这些偏好对把“少报一个看得见的车位”当成了更好的回答。发布的 DPO 和 KTO 模型就是用这份数据训练的。测试 `test_released_augmented_pairs_all_have_extra_predicted_slots` 会核对这一点。

**2. 增强图片在实验后被重新生成过。**`results/mining/` 中的预测可以逐字节复现发布版的 567 对数据（测试中会校验），但这 140 对引用的增强图片已经不是当时那张，图片和标签对不上。详情见 [`results/mining/NOTE.md`](results/mining/NOTE.md)。两个问题涉及的是同一批 140 对。

本仓库发布的是实验当时的数据和模型，没有重新训练。如果想按修正后的规则重建并重训（需要 GPU）：

```bash
uv run python data/augment_crop.py --source train_sft_correct          # 固定种子重新生成增强数据
uv run python data/augment_perspective.py --source train_sft_correct
pss serve saves/merged/enable_vit_correct                              # 另开一个终端
bash dpo/mine_hardcases.sh
uv run python dpo/build_dpo_data.py --augment-filter intended --num-easy 330
bash dpo/train.sh dpo && bash dpo/export.sh dpo && bash dpo/evaluate.sh dpo
```

另外，训练日志显示当时训练了 72 步 × batch 8（569–576 条），比 567 条略多几条，原因已无法追溯。

## 目录

```
build_dpo_data.py     难样本 + 简单样本 → 偏好数据
configs/              dpo.yaml、kto.yaml，以及 merge/
results/mining/       基座模型的挖掘预测（历史记录）
results/{dpo,kto}/    测试集预测、指标、错误分析、复核清单
```

Loss 曲线：[dpo](../docs/images/loss/dpo.png) · [kto](../docs/images/loss/kto.png)
