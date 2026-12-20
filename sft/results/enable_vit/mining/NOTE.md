# 关于本目录（历史记录）

这里是 enable_vit 模型在 **2026-04-30** 对训练集、crop 增强和透视增强数据的预测，用于找出错误标注。最终的修正记录见 [`data/corrections/train.json`](../../../../data/corrections/train.json)。

当时的增强图片没有固定随机种子，并且在 2026-10-31 被重新生成覆盖。因此 `train_cut.*` 和 `train_perspective.*` 对应的图片已经不在数据集里：它们的数字和 bad case 清单可以复算，但无法对照图片查看。`train.*` 使用的是原图，不受影响。

重新生成（结果写入 `outputs/enable_vit/mining/`，可以对照图片复核）：

```bash
uv run python data/augment_crop.py --source train_sft
uv run python data/augment_perspective.py --source train_sft
pss serve saves/merged/enable_vit        # 另开一个终端
bash sft/mine_badcases.sh enable_vit
```
