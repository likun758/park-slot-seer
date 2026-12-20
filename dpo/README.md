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
- 无中生有减少、漏检增加，看起来像是“用不输出替代输出错误”。但训练数据里有 62 对偏好对倾向于少报一个真实存在的车位（见[增强图上的难样本](#增强图上的难样本)），所以漏检的增加不能全部归因于 DPO 的目标。DPO 新增的 7 个漏检中有 2 个贴着图片边缘；整个测试集里贴边的车位约占 13%。样本太少，无法下结论。

## 运行

```bash
# 1. 挖掘难样本：用基座模型预测修正后的训练集及其增强数据
uv run python data/augment_crop.py --source train_sft_correct
uv run python data/augment_perspective.py --source train_sft_correct
pss serve saves/merged/enable_vit_correct      # 另开一个终端
bash dpo/mine_hardcases.sh                     # → outputs/dpo/mining/

# 2. 构建偏好数据
uv run python dpo/build_dpo_data.py            # → data/parking/train_dpo.json

# 3. 训练、合并、评测（kto 同理）
bash dpo/train.sh dpo && bash dpo/export.sh dpo
pss serve saves/merged/dpo                     # 另开一个终端
bash dpo/evaluate.sh dpo                       # → outputs/dpo/
```

## 难样本挖掘

![DPO 偏好数据的构建](../docs/images/dpo_data.svg)

基座模型在修正后训练数据上的表现：

| 数据 | 最大框准确率 |
|---|---|
| 修正后训练集 | 98.4 |
| crop 增强 | 84.9 |
| 透视增强 | 91.8 |

参考预测在 `results/mining/`。

[`build_dpo_data.py`](build_dpo_data.py) 的规则如下：

- **难样本**：面积最大的框读错的图片。`chosen` 是标注，`rejected` 是模型的错误回答。
  - 只从修正后训练集原图和透视增强中取。crop 产生的难样本在实验中会导致掉点，所以不使用。†
  - 每张原图只用一次，按 4 位图片编号去重。
- **简单样本**：从最大框预测正确的样本中随机抽 500 条（seed 42），去掉两边都为空的。`rejected` 是模型自己的回答，412 对里有 387 对和 `chosen` 的车位号完全相同，只差框的坐标，所以它们主要是把框往标注的位置拉。
- **增强图上的样本**：只使用预测的车位比标注多的样本。

| | 训练用 | 发布的 `train_dpo.json` |
|---|---|---|
| 难样本：原图 + 透视 | 37 + 118 = **155** | 37 |
| 简单样本：原图 + 透视 + crop | 390 + 14 + 8 = **412** | 390 |
| 合计 | **567**（难:简单 ≈ 1:2.7） | **427** |

发布的 DPO / KTO 模型是用这 567 对训练的。其中 140 对在增强图上，而那批增强图片没有保留下来（数据集里的增强图片是之后重新生成的），所以数据集里的 `train_dpo.json` 只包含原图上的 427 对。下面的命令可以逐字节复现它；去掉 `--original-images-only` 则复现训练用的 567 对。两者都由测试校验。

```bash
uv run python dpo/build_dpo_data.py --mining-dir dpo/results/mining --original-images-only --output outputs/dpo/train_dpo_reference.json
```

调参时的经验是难:简单 ≈ 1:3 最好，试过 1:5，以及 300、500、800、1000 条简单样本。† 抽 500 条再去掉 88 条空样本后，实际是 1:2.7。

### 增强图上的难样本

增强时，有多个车位的图片里，被图片边缘切掉一部分的车位会从标注中删除，但车位号可能仍然读得出来。所以“预测的车位比标注多”有两种情况。用原图的标注核对 118 条透视难样本里模型多读出的车位号：

- **62 条**在原图标注里：模型读对了一个被增强删掉的车位。这样的偏好对里 `chosen` 少了这个车位，倾向于让模型少报一个真实存在的车位。
- **53 条**不在原图标注里：模型的幻觉或误读，是合理的难样本。
- 另有 3 条两种情况都有。

这批样本参与了发布模型的训练，可能是 DPO 漏检增加的原因之一。重新构建时，可以排除多读出的车位号出现在原图标注里的样本。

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

训练日志显示当时训练了 72 步 × batch 8（569–576 条），比 567 条略多几条，原因已无法追溯。

## 目录

```
build_dpo_data.py     难样本 + 简单样本 → 偏好数据
configs/              dpo.yaml、kto.yaml，以及 merge/
results/mining/       基座模型的挖掘预测（历史记录）
results/{dpo,kto}/    测试集预测、指标、错误分析、复核清单
```

Loss 曲线：[dpo](../docs/images/loss/dpo.png) · [kto](../docs/images/loss/kto.png)
