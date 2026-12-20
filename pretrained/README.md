# pretrained/ — 基座模型

存放训练所用的基座模型 [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)，约 4 GB。本目录的内容不进 git，只有这个说明和 `.gitkeep` 占位文件。

## 获取

```bash
bash data/download.sh          # ModelScope；也可以用 bash data/download.sh hf
```

下载后的结构：

```
pretrained/
└── Qwen3-VL-2B-Instruct/      config.json、model.safetensors、tokenizer 等
```

## 谁会用到

- `sft/configs/*.yaml`、`sft/configs/merge/*.yaml`：`model_name_or_path: pretrained/Qwen3-VL-2B-Instruct`
- DPO/KTO 不直接使用它：它们基于合并后的 SFT 模型 `saves/merged/enable_vit_correct`

如果模型放在其他位置，可以建一个软链接（`ln -s /path/to/Qwen3-VL-2B-Instruct pretrained/`），或者修改上面几个配置文件中的路径。
