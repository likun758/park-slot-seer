# saves/merged/ — 合并后的完整模型

把 LoRA adapter 合并进基座后得到的完整模型，可以直接用 vLLM 部署。每个约 4 GB，内容不进 git。

```
saves/merged/
├── lm/                    bash sft/export.sh lm
├── enable_vit/            bash sft/export.sh enable_vit
├── enable_vit_correct/    bash sft/export.sh enable_vit_correct    ← DPO/KTO 的基座，需要先合并它
├── dpo/                   bash dpo/export.sh dpo                   ← 最终模型
└── kto/                   bash dpo/export.sh kto
```

## 用法

```bash
pss serve saves/merged/dpo                 # 启动 vLLM 服务（:8000）
bash dpo/evaluate.sh dpo                   # 另开一个终端进行评测
```

## 合并关系

| 模型 | 基座 | adapter |
|---|---|---|
| `lm`、`enable_vit`、`enable_vit_correct` | `pretrained/Qwen3-VL-2B-Instruct` | `saves/<阶段>/` |
| `dpo`、`kto` | `saves/merged/enable_vit_correct` | `saves/<阶段>/` |

已发布的最终模型（相当于这里的 `dpo/`）也可以直接下载：`uv run hf download timek/park-slot-seer-qwen3vl-2b --local-dir saves/merged/dpo`。
