# ② SFT

本目录包含三个 LoRA SFT 阶段，每个阶段都只改动一个变量：

| 阶段 | 改动 | 配置 | 最大框准确率<br>`test` / `test_correct` |
|---|---|---|---|
| `lm` | 只训语言模型（LLaMA-Factory 默认冻结视觉编码器） | [`configs/lm.yaml`](configs/lm.yaml) | 74.0 / 74.8 |
| `enable_vit` | 解冻视觉编码器 | [`configs/enable_vit.yaml`](configs/enable_vit.yaml) | 87.0 / **88.8** |
| `enable_vit_correct` | 改用修正后的训练标签 | [`configs/enable_vit_correct.yaml`](configs/enable_vit_correct.yaml) | 86.2 / 88.4 |

数字可以离线复算：`uv run pss evaluate results/<阶段>/<文件>.json`，换一套标签打分则加 `--gt`。

## 运行

```bash
bash sft/train.sh enable_vit                # LoRA → saves/enable_vit/
bash sft/export.sh enable_vit               # 合并 → saves/merged/enable_vit/
pss serve saves/merged/enable_vit           # 另开一个终端，启动 vLLM 服务
bash sft/evaluate.sh enable_vit             # 预测、指标、错误分析、bad case → outputs/enable_vit/
bash sft/mine_badcases.sh enable_vit        # 预测训练集及增强数据 → 人工复核清单
```

加上 `DRY_RUN=1` 只打印将要执行的命令，不真正运行。`results/` 中的参考结果不会被覆盖。

## 阶段 1 `lm`：只训语言模型

| 参数 | 取值 | 依据 |
|---|---|---|
| `lora_rank` / `lora_alpha` | 16 / 32 | † 试过 8、16、32、64、128：太大容易过拟合，太小拟合不够 |
| `learning_rate` | 1e-4 | † LoRA 可以用较大学习率；全参微调试过 1e-5 和 5e-6 |
| `num_train_epochs` | 5 | † 试过 3、5、10，5 最稳定 |
| batch | 8 × 1 | 单张 96 GB 显卡 |
| `cutoff_len` | 20480 | 图片 token 较多，从 2048 调大 |
| 验证集 | 无 | 只有 2500 张高质量图片，全部用于训练 |

† 表示调参经验，当时的对比日志没有保留，仅作记录。

**结果**：反复调参仍然卡在 74% 左右（`results/lm/`）。原因是 LLaMA-Factory 默认冻结视觉编码器（`freeze_vision_tower: true`），而车位号常出现在远景、斜视角或地面喷涂上，通用的视觉特征不够用。

## 阶段 2 `enable_vit`：解冻视觉编码器

设置 `freeze_vision_tower: false`，`freeze_multi_modal_projector: true`。可训练参数从 0.8% 增加到 1.13%。

- 同时解冻编码器和 projector 时，训练不稳定，并且会过拟合；只解冻编码器效果最好。
- **结果：+14 pp，是整个项目最大的一次提升。**训练一个阶段约 25 分钟（单卡）。

### 用这个模型反过来清洗数据

模型在训练集上已经达到 97.2%，说明它记住了训练图片和标签的对应关系，即使标签是错的。因此对训练集先做增强，再看模型在这些"没见过"的图片上哪里出错：

| 数据（enable_vit 模型） | 最大框准确率 | 预测文件 |
|---|---|---|
| 训练集原图 | 97.2 | `results/enable_vit/mining/train.json` |
| crop 增强 | 84.9 | `results/enable_vit/mining/train_cut.json` |
| 透视增强 | 90.2 | `results/enable_vit/mining/train_perspective.json` |
| 测试集 | 87.0 | `results/enable_vit/test.json` |

三份训练集预测按图片去重后，得到 673 个 bad case（`mining/badcases.json`）；测试集有 62 个（`test_badcases.json`）。逐个人工复核后，修正了训练集 31 条、测试集 13 条标注，修正记录见 [`data/corrections/`](../data/corrections/)。

## 阶段 3 `enable_vit_correct`：用修正后的标签训练

只把数据集换成 `train_parking_correct`，其他与阶段 2 相同。

**结果需要放在同一套标签下比较。**原始记录写的是"87.0 → 88.4"，但这两个数分别用的是修正前和修正后的测试标签。统一用同一套标签打分：

| 评测标签 | enable_vit | enable_vit_correct |
|---|---|---|
| `test` | 87.0 | 86.2 |
| `test_correct` | 88.8 | 88.4 |

两者相差 1–2 张图，在噪声范围内（±1.4 pp）。所以**修正训练标签本身没有带来可测量的准确率提升**。它的价值在下一步：标签干净了，难样本挖掘才不会把标注错误误当成模型错误。这个模型也是 DPO 和 KTO 的基座。

### 剩余错误

`results/enable_vit_correct/test_correct_errors.json` 中的错误分布：

| 错误类型 | 占比 |
|---|---|
| 字符错检（读错某个字符，如 C307 ↔ C370） | 30.5% |
| 漏检 | 22.0% |
| 无中生有 | 19.5% |
| 内容缺失（少读字符） | 12.7% |
| 缺失、多余、替换的组合 | 15.3% |

复核后确认，剩下的基本都是真正难以识别的样本。对这类样本，输出错误编号的后果比不输出更严重，这就是 [DPO 阶段](../dpo/) 要解决的问题。

## 目录

```
configs/<阶段>.yaml          训练配置（每个文件都是完整的，不依赖其他文件）
configs/merge/<阶段>.yaml    LoRA 合并配置
results/<阶段>/              参考结果：预测（.json）、指标（.log）、错误分析（_errors）、复核清单（_badcases）
results/enable_vit/mining/   用于清洗数据的训练集预测（历史记录，见 NOTE.md）
```

Loss 曲线：[lm](../docs/images/loss/lm.png) · [enable_vit](../docs/images/loss/enable_vit.png) · [enable_vit_correct](../docs/images/loss/enable_vit_correct.png)
