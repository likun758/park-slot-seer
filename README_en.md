# park-slot-seer

English | [中文](README.md)

Parking-slot number grounding with **Qwen3-VL-2B**: given a photo from an underground car park, the model returns every painted slot number with its bounding box (Qwen3-VL's 0-1000 coordinates).

```json
[{"text_content": "G194", "bbox_2d": [477, 656, 623, 821]}, {"text_content": "G195", "bbox_2d": [610, 538, 682, 609]}]
```

<p align="center"><img src="docs/images/examples/annotated_test_0045.jpg" width="640"></p>

The focus is a reproducible post-training loop rather than the architecture: **clean the labels using the model's own mistakes → SFT → hard-case DPO/KTO**. All code, configs, per-stage predictions, evaluation logs and the manual label corrections are published, and every metric can be recomputed offline.

## Results

| Model | Largest-box acc. | End-to-end F1 |
|---|---|---|
| SFT, language model only | 74.8 | 0.667 |
| SFT + unfrozen vision encoder | 88.8 | 0.838 |
| SFT + vision encoder + corrected training labels | 88.4 | 0.822 |
| **+ DPO** ⭐ | **89.2** | 0.829 |
| Gemini-3-Flash-Preview (zero-shot) | 78.0 | 0.266 |
| Qwen3-VL-Plus (zero-shot) | 76.0 | 0.628 |

These are scores on 500 test images with the corrected labels. The main metric, **largest-box accuracy**, asks whether the predicted box with the largest area has a correct number. The full table and the analysis are in [eval/](eval/README.md); the main points are:

- The big gain comes from **unfreezing the vision encoder** (+14 pp).
- The later stages are within noise of each other (±1.4 pp).
- Part of the original "label cleaning" gain came from correcting the *test* labels.

## Layout

| Directory | Purpose |
|---|---|
| [`data/`](data/) | download, format conversion, 44 manual label corrections (recorded in `data/corrections/`), augmentation |
| [`sft/`](sft/) | the three SFT stages (`lm` → `enable_vit` → `enable_vit_correct`): configs, training, evaluation, bad-case mining |
| [`dpo/`](dpo/) | hard-case mining, preference data, DPO / KTO |
| [`eval/`](eval/) | cross-stage comparison, commercial baselines, conclusions |
| [`src/park_slot_seer/`](src/park_slot_seer/) | shared library and the `pss` command (serve, predict, evaluate, analyze, visualize) |

Runtime directories (contents stay local; each has a README explaining it): `data/parking/` (dataset, LLaMA-Factory's `dataset_dir`), `pretrained/` (base model), `saves/` (LoRA adapters; merged models in `saves/merged/`), `outputs/` (your own runs).

The stage READMEs are written in Chinese.

## Quick start

```bash
uv sync && uv run pytest                              # recompute every published number (no GPU)
uv run python eval/compare_stages.py

uv sync --extra serve --extra train                   # Linux + GPU
bash data/download.sh hf                              # base model + dataset
uv run pss serve timek/park-slot-seer-qwen3vl-2b      # in another terminal
uv run pss predict --data data/parking/test_correct.json --output outputs/released/test_correct.json
```

To reproduce the whole pipeline, follow the READMEs of `data/` → `sft/` → `dpo/` → `eval/`. Each step is one command.

## Data and models

| | ModelScope | Hugging Face |
|---|---|---|
| Dataset | [likun758/park-slot-seer-data](https://modelscope.cn/datasets/likun758/park-slot-seer-data) | [timek/park-slot-seer-data](https://huggingface.co/datasets/timek/park-slot-seer-data) |
| Model (DPO, merged) | [likun758/park-slot-seer-qwen3vl-2b](https://modelscope.cn/models/likun758/park-slot-seer-qwen3vl-2b) | [timek/park-slot-seer-qwen3vl-2b](https://huggingface.co/timek/park-slot-seer-qwen3vl-2b) |
| LoRA adapters, all stages | [likun758/park-slot-seer-lora](https://modelscope.cn/models/likun758/park-slot-seer-lora) | [timek/park-slot-seer-lora](https://huggingface.co/timek/park-slot-seer-lora) |

> ⚠️ The augmented images were regenerated after the experiments, so 140 of the 567 pairs in the released `train_dpo.json` no longer match their images. See [data/README.md](data/README.md).

## License

The code is released under [Apache-2.0](LICENSE). The model is fine-tuned from [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) (Apache-2.0). The dataset's license is to be decided by the author.
