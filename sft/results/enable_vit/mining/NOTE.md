# 关于本目录

这里是 enable_vit 模型在实验时对训练集、crop 增强和透视增强数据的预测，用于找出错误标注。最终的修正记录见 [`data/corrections/train.json`](../../../../data/corrections/train.json)。

`train_cut.*` 和 `train_perspective.*` 是在当时的一批增强图片上预测的。那批图片没有固定随机种子，也没有保留下来；数据集里的增强图片是之后重新生成的。所以这两份预测的数字和 bad case 清单可以复算，但不能对照图片查看。`train.*` 使用的是原图，不受影响。

在当前数据集上重新挖掘（结果写入 `outputs/enable_vit/mining/`，可以对照图片复核，需要 GPU）：

```bash
pss serve saves/merged/enable_vit        # 另开一个终端
bash sft/mine_badcases.sh enable_vit
```
