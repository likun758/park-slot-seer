# data/parking/ — 数据集

下载的数据集放在这里，它同时是 LLaMA-Factory 的 `dataset_dir`：配置中写的是 `dataset_dir: data/parking`，标注里的图片路径也相对于这个目录。内容约 2.2 GB，不进 git，只有这个说明和 `.gitkeep` 占位文件。

## 获取

```bash
bash data/download.sh          # ModelScope；也可以用 bash data/download.sh hf
```

下载会跳过数据集仓库自带的 README.md，避免覆盖本说明；下载后还会把 git 中的 `data/dataset_info.json` 复制进来。

## 内容

```
data/parking/
├── train_images/  test_images/                       原图 2500 + 500 张
├── train_labels_with_bbox.json  test_labels_with_bbox.json      原始标注
├── train_sft.json  test.json                         python data/prepare_sft.py
├── train_sft_correct.json  test_correct.json         python data/apply_corrections.py
├── train_images_{cut,perspective}{,_correct}/        python data/augment_{crop,perspective}.py
├── train_sft_{cut,perspective}{,_correct}.json
├── train_dpo.json                                    python dpo/build_dpo_data.py
└── dataset_info.json                                 从 data/dataset_info.json 复制
```

格式说明、清洗过程和已知问题见 [`data/README.md`](../README.md)。

用 `PSS_DATA_DIR=data/parking uv run pytest tests/test_data.py` 可以检查这里的标注文件能否由脚本逐字复现。
