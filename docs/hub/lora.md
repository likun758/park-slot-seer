---
license: apache-2.0
base_model: Qwen/Qwen3-VL-2B-Instruct
tags:
- lora
- llama-factory
- qwen3-vl
- parking
---

# park-slot-seer-lora

The LoRA adapters of every training stage of [park-slot-seer](https://github.com/likun758/park-slot-seer), with their training logs (`trainer_log.jsonl`, `training_loss.png`). They are trained with LLaMA-Factory 0.9.4, rank 16 and alpha 32.

| Folder | Stage | Base | Largest-box acc. (`test_correct`) |
|---|---|---|---|
| `lm/` | LoRA SFT, language model only | Qwen3-VL-2B-Instruct | 74.8 |
| `enable_vit/` | + vision encoder unfrozen | Qwen3-VL-2B-Instruct | 88.8 |
| `enable_vit_correct/` | + cleaned training labels | Qwen3-VL-2B-Instruct | 88.4 |
| `dpo/` | DPO on hard cases | merged `enable_vit_correct` | 89.2 |
| `kto/` | KTO on hard cases | merged `enable_vit_correct` | 89.2 |

The DPO and KTO adapters were trained on the released `train_dpo.json`, which has a known issue: 140 of its 567 pairs, built from augmented images, prefer an answer that omits a slot near the image border (see `dpo/README.md` in the code repository). Stages 2–4 are not significantly different from each other on the test set.

To merge an adapter, put the folder at `saves/<stage>/` in the code repository and run `bash sft/export.sh <stage>` (or `bash dpo/export.sh dpo|kto`). DPO and KTO are trained on top of the merged stage-3 model, so merge `enable_vit_correct` first.
