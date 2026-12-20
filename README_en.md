# park-slot-seer

English | [中文](README.md)

Parking-slot number grounding with **Qwen3-VL-2B**: given a photo from an underground car park, the model returns every painted slot number with its bounding box (Qwen3-VL's 0-1000 coordinates).

```json
[{"text_content": "G194", "bbox_2d": [477, 656, 623, 821]}, {"text_content": "G195", "bbox_2d": [610, 538, 682, 609]}]
```

<p align="center"><img src="docs/images/examples/annotated_test_0045.jpg" width="640"></p>

The focus is a reproducible post-training loop rather than the architecture: **clean the labels using the model's own mistakes → SFT → hard-case DPO/KTO**. All code, configs, per-stage predictions, evaluation logs and the manual label corrections are published, and every metric can be recomputed offline.

## Results

| Model | Largest-box acc. | End-to-end F1 | Exact match |
|---|---|---|---|
| SFT, language model only (`lm`) | 74.8 | 0.667 | 65.6 |
| SFT + unfrozen vision encoder (`enable_vit`) | 88.8 | **0.838** | **81.4** |
| SFT + vision encoder + corrected training labels (`enable_vit_correct`) | 88.4 | 0.822 | 80.6 |
| + DPO (`dpo`, the released model) | **89.2** | 0.829 | 80.6 |
| + KTO (`kto`) | **89.2** | 0.827 | 80.6 |
| Gemini-3-Flash-Preview (zero-shot) | 78.0 | 0.266 | 35.4 |
| Qwen3-VL-Plus (zero-shot) | 76.0 | 0.628 | 56.4 |

These are scores on 500 test images with the corrected labels. The main metric, **largest-box accuracy**, asks whether the predicted box with the largest area has a correct number. The full table and the analysis are in [eval/](eval/README.md); the main points are:

- **The only clear gain is unfreezing the vision encoder** (+14 pp; per image, 79 fixed and 9 broken, McNemar p < 0.001).
- **The later stages are not significantly different.** DPO fixes 4 images of its base and breaks none (p = 0.12). It leads only on largest-box accuracy; `enable_vit` has the best end-to-end F1 and exact-match rate.
- **Correcting the training labels gave no measurable gain.** The originally recorded "87.0 → 88.4" came entirely from correcting the *test* labels; on the same labels the two models score 88.8 and 88.4.
- Every model was trained once. Retraining with corrected labels alone flipped the result on 28 images, so single-run noise is large.

## Pipeline and architecture

![Pipeline](docs/images/pipeline.svg)

![Architecture](docs/images/architecture.svg)

The diagrams are labelled in Chinese. Top: labels are cleaned using the model's own mistakes, then three SFT stages, then DPO/KTO on the hard cases that remain. Bottom: the stage directories drive LLaMA-Factory (train / export) and the `pss` CLI (serve / predict / evaluate / analyze); data, weights and run outputs live in local runtime directories.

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

> ⚠️ **Known issues with the released DPO data** (see [dpo/README.md](dpo/README.md)):
> 1. The filter for augmented images was reversed when the pairs were built. All 140 augmented pairs are cases where the label lost a slot that the model read correctly, so they teach the model to omit visible slots. `build_dpo_data.py --augment-filter intended` implements the intended rule; it has not been trained yet.
> 2. The augmented images were regenerated after the experiments, so those 140 pairs no longer match their images.
>
> The released DPO model was trained on this data, and the weights on the Hub were re-merged later and have not been re-evaluated on a GPU.

## License

The code is released under [Apache-2.0](LICENSE). The model is fine-tuned from [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) (Apache-2.0). The dataset's license is to be decided by the author.
