# 关于本目录（历史记录）

这里是 enable_vit_correct 模型在 **2026-04-30** 对修正后训练集、crop 增强和透视增强数据的预测，是发布版 `train_dpo.json`（567 对）的来源：

```bash
uv run python dpo/build_dpo_data.py --mining-dir dpo/results/mining --output outputs/dpo/train_dpo_reference.json
```

可以逐字节复现发布版 `train_dpo.json`，测试中会校验哈希。

增强图片后来在 2026-10-31 被重新生成覆盖，当时没有固定种子。因此 `train_cut_correct.*` 和 `train_perspective_correct.*` 中的路径虽然还能找到文件，但**图片内容已经不是当时那张**。

另外，这批预测引用的是第一轮增强目录（`train_images_cut/`、`train_images_perspective/`），而不是 `*_correct` 目录；其中透视那一份是从修正前的标签生成的。

结果是：567 对中有 140 对（`images` 位于增强目录下的那些）与现存图片对不上。在 GPU 上重建一致的数据：

```bash
uv run python data/augment_crop.py --source train_sft_correct
uv run python data/augment_perspective.py --source train_sft_correct
pss serve saves/merged/enable_vit_correct      # 另开一个终端
bash dpo/mine_hardcases.sh
uv run python dpo/build_dpo_data.py            # → data/parking/train_dpo.json
```
