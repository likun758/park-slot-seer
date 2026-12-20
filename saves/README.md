# saves/ — 训练产物（LoRA adapter）

LLaMA-Factory 的训练输出目录，每个阶段一个子目录。本目录的内容不进 git，只有这个说明和 `.gitkeep` 占位文件。

```
saves/
├── lm/                    bash sft/train.sh lm
├── enable_vit/            bash sft/train.sh enable_vit
├── enable_vit_correct/    bash sft/train.sh enable_vit_correct
├── dpo/                   bash dpo/train.sh dpo
├── kto/                   bash dpo/train.sh kto
└── merged/                合并后的完整模型，见 merged/README.md
```

每个阶段目录中包含：

- `adapter_model.safetensors`、`adapter_config.json`：LoRA 权重：只训语言模型时约 70 MB，解冻 ViT 后约 100 MB（rank 16）
- `trainer_log.jsonl`、`training_loss.png`：训练日志和 loss 曲线（`uv run python docs/images/src/gen_examples.py` 会把曲线复制到 `docs/images/loss/`）
- `checkpoint-*/`：中间 checkpoint

## 直接使用已发布的 adapter

不想自己训练时，可以下载已发布的各阶段 adapter：

```bash
uv sync --extra download
uv run hf download timek/park-slot-seer-lora --local-dir saves --exclude README.md
# 或者：uv run modelscope download --model likun758/park-slot-seer-lora --local-dir saves --exclude README.md
```

下载后，子目录名与上面的结构一致，可以直接运行 `bash sft/export.sh <阶段>` 进行合并。`--exclude README.md` 避免模型卡片覆盖本说明。
