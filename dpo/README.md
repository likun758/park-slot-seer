# ③ DPO / KTO

**目标**：对难样本，输出错误编号的后果比不输出更严重。所以要让模型在拿不准时不输出，而不是输出错误的编号。基座是 SFT 阶段 3（`enable_vit_correct`）合并后的模型。

| 阶段 | 配置 | 最大框准确率（`test_correct`） | 无中生有 | 漏检 | bad case |
|---|---|---|---|---|---|
| 基座 `enable_vit_correct` | — | 88.4 | 23 | 26 | 54 |
| `dpo` | [`configs/dpo.yaml`](configs/dpo.yaml) | **89.2** | 19 | 31 | 50 |
| `kto` | [`configs/kto.yaml`](configs/kto.yaml) | **89.2** | 18 | 32 | 50 |

后三列来自 `results/<阶段>/test_correct_errors.json` 和 `test_correct_badcases.json`。DPO 和 KTO 的变化方向符合预期：无中生有减少，漏检增加，也就是用"不输出"替代了"输出错误"。准确率多对了 4 张图（+0.8 pp），仍在 ±1.4 pp 的噪声范围内。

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

基座模型在修正后训练数据上的表现：

| 数据 | 最大框准确率 |
|---|---|
| 修正后训练集 | 98.4 |
| crop 增强 | 84.9 |
| 透视增强 | 91.8 |

参考预测在 `results/mining/`。

[`build_dpo_data.py`](build_dpo_data.py) 的规则如下：

- **难样本（155 条）**：最大框预测错误的样本。`chosen` 是真值，`rejected` 是模型的错误回答。
  - 在增强数据上，只保留模型预测框数**多于**真值的样本：增强可能把某个框裁出了标注，而模型依然读出了它，这种情况不算模型错误。
  - crop 产生的难样本会导致掉点，所以不使用。
  - 每张原图只用一次，按图片编号去重。
- **简单样本（412 条）**：从预测正确的样本中随机抽 500 条（seed 42），去掉真值和预测都为空的样本。`rejected` 是模型自己的回答，作用是防止模型在已经做对的样本上退化。
- **配比**：难:简单 ≈ 1:3 效果最好。† 试过 1:5，简单样本数量试过 300、500、800、1000。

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

## ⚠️ 发布版 `train_dpo.json` 的已知问题

`results/mining/` 中的预测可以逐字节复现发布版的 567 对数据（测试中会校验）。但其中 **140 对**引用的增强图片后来被重新生成过，图片和标签已经对不上。详情和重建步骤见 [`results/mining/NOTE.md`](results/mining/NOTE.md)。

另外，训练日志显示当时训练了 72 步 × batch 8（569–576 条），比 567 条略多几条，原因已无法追溯。

## 目录

```
build_dpo_data.py     难样本 + 简单样本 → 偏好数据
configs/              dpo.yaml、kto.yaml，以及 merge/
results/mining/       基座模型的挖掘预测（历史记录）
results/{dpo,kto}/    测试集预测、指标、错误分析、复核清单
```

Loss 曲线：[dpo](../docs/images/loss/dpo.png) · [kto](../docs/images/loss/kto.png)
