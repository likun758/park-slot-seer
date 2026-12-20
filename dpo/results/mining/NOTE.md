# 关于本目录

这里是 enable_vit_correct 模型在实验时对修正后训练集、crop 增强和透视增强数据的预测，是 DPO 偏好数据的来源：

```bash
# 训练用的 567 对
uv run python dpo/build_dpo_data.py --mining-dir dpo/results/mining --output outputs/dpo/train_dpo_full.json
# 数据集里发布的 427 对（只保留原图上的样本）
uv run python dpo/build_dpo_data.py --mining-dir dpo/results/mining --original-images-only --output outputs/dpo/train_dpo_reference.json
```

两者都可以逐字节复现，测试中会校验哈希。

`train_cut_correct.*` 和 `train_perspective_correct.*` 是在当时的一批增强图片上预测的。那批图片没有固定随机种子，也没有保留下来；数据集里同名路径下的增强图片是之后重新生成的，不是同一张。所以这两份预测的数字可以复算，但不能对照图片查看。`train_correct.*` 使用的是原图，不受影响。

在当前数据集上重新挖掘（需要 GPU）：

```bash
pss serve saves/merged/enable_vit_correct      # 另开一个终端
bash dpo/mine_hardcases.sh
uv run python dpo/build_dpo_data.py            # → data/parking/train_dpo.json
```
