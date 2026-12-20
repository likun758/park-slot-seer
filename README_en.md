# park-slot-seer

English | [中文](README.md)

Parking-slot number grounding with **Qwen3-VL-2B**: given a photo of an underground car park, the model returns every painted slot number with its bounding box, in Qwen3-VL's 0–1000 normalised coordinates.

```json
[{"text_content": "G194", "bbox_2d": [477, 656, 623, 821]}, {"text_content": "G195", "bbox_2d": [610, 538, 682, 609]}]
```

<p align="center"><img src="docs/images/examples/annotated_test_0045.jpg" width="640"><br><sub>Output of the DPO model on test image test_0045</sub></p>

The focus is a **reproducible post-training pipeline** rather than the model architecture:

1. **Label cleaning**: use the model's own mistakes to locate label errors, review them by hand and fix them;
2. **SFT** in three stages, isolating the effect of unfreezing the vision encoder and of correcting the training labels;
3. **Preference optimisation**: DPO / KTO on the hard cases the model still gets wrong, so that it gives no answer rather than a wrong number when it is unsure.

The dataset has 3,000 car-park photos (2,500 train, 500 test; about a fifth show no slot number), each slot number labelled with its text and bounding box. All code, training configs, per-stage predictions, evaluation logs and manual label corrections are published, and **every published metric can be recomputed without a GPU**.

## Results

Scores on 500 test images with the corrected labels (`test_correct`). The main metric, **largest-box accuracy**, asks whether the predicted box with the largest area has the correct number.

| Model | Largest-box acc. | End-to-end F1 | Exact match |
|---|---|---|---|
| SFT, language model only (`lm`) | 74.8 | 0.667 | 65.6 |
| SFT + unfrozen vision encoder (`enable_vit`) | 88.8 | **0.838** | **81.4** |
| SFT + vision encoder + corrected training labels (`enable_vit_correct`) | 88.4 | 0.822 | 80.6 |
| + DPO (`dpo`, the released model) | **89.2** | 0.829 | 80.6 |
| + KTO (`kto`) | **89.2** | 0.827 | 80.6 |
| Gemini-3-Flash-Preview (zero-shot) | 78.0 | 0.266 | 35.4 |
| Qwen3-VL-Plus (zero-shot) | 76.0 | 0.628 | 56.4 |

Findings (adjacent stages are compared per image with McNemar's test):

- **The only clear gain comes from unfreezing the vision encoder**: +14 pp; per image, 79 fixed and 9 broken, p < 0.001.
- **The later stages are not significantly different.** DPO fixes 4 images of its base and breaks none (p = 0.12): consistent, but too few to be conclusive. DPO leads only on largest-box accuracy; `enable_vit` has the best end-to-end F1 and exact-match rate.
- **Correcting the training labels gave no measurable gain.** The experiments recorded `enable_vit` 87.0 → `enable_vit_correct` 88.4, but the first was scored on the original test labels and the second on the corrected ones. On the same labels the two models score 88.8 and 88.4: the gain came entirely from correcting the *test* labels.
- **Single-run noise is large.** Each model was trained once; retraining with corrected labels alone flipped the result on 28 images.

Metric definitions, the full tables and the per-image analysis are in [`eval/`](eval/README.md).

## Method

| Step | What happens | Details |
|---|---|---|
| ① Data | convert the raw labels to ShareGPT; build crop / perspective augmentations to show the model unseen views; apply 44 manual corrections (31 train, 13 test) | [`data/`](data/README.md) |
| ② SFT | `lm` (language model only) → `enable_vit` (vision encoder unfrozen) → mine and review bad cases with `enable_vit` → `enable_vit_correct` (retrained on corrected labels) | [`sft/`](sft/README.md) |
| ③ DPO / KTO | predict the training set with `enable_vit_correct`, pair the hard cases (largest box wrong) with easy ones, train `dpo` and `kto` | [`dpo/`](dpo/README.md) |
| ④ Evaluation | score every model on the same labels, compare with zero-shot commercial baselines, run per-image paired tests | [`eval/`](eval/README.md) |

The diagram below shows the full pipeline (labelled in Chinese): the four columns are the four stage directories, and time runs from top to bottom.

![Pipeline](docs/images/pipeline.svg)

## Requirements

- Python ≥ 3.12, dependencies managed with [uv](https://docs.astral.sh/uv/).
- Recomputing the metrics needs only `uv sync` and runs anywhere; training and serving need Linux and an NVIDIA GPU (the full reproduction used a single 96 GB GPU).
- The project's command-line tool `pss` is installed in `.venv` by `uv sync`: run it as `uv run pss ...`, or as plain `pss ...` once `.venv` is activated. See [The `pss` command](#the-pss-command).

Optional dependency groups:

| Extra | Contents | For |
|---|---|---|
| `download` | huggingface-hub, modelscope | downloading the base model, dataset and released weights |
| `train` | LLaMA-Factory 0.9.4, torch 2.8 (includes `download`) | training and merging |
| `serve` | vLLM 0.11 (Linux only) | serving |
| `augment` | albumentations, opencv | data augmentation |
| `baseline` | openai, google-genai | commercial baselines; API keys go in `.env` (see `.env.example`) |

## Quick start

### Recompute every metric (no GPU)

```bash
uv sync
uv run pytest                                          # every published number is recomputed from the published files
uv run pss evaluate dpo/results/dpo/test_correct.json  # re-score one model
uv run python eval/compare_stages.py                   # cross-stage comparison -> eval/results/summary.md
```

### Run the released model (Linux + GPU)

```bash
uv sync --extra download --extra serve
bash data/download.sh hf                               # base model + dataset (default source: ModelScope)
uv run pss serve timek/park-slot-seer-qwen3vl-2b       # in another terminal: start the vLLM server
uv run pss predict --data data/parking/test_correct.json --output outputs/released/test_correct.json
```

### Reproduce the whole pipeline (Linux + GPU)

```bash
uv sync --extra train --extra serve --extra augment
```

Then follow [`data/`](data/README.md) → [`sft/`](sft/README.md) → [`dpo/`](dpo/README.md) → [`eval/`](eval/README.md); each README gives the commands for its step (the stage READMEs are in Chinese). One SFT stage, for example:

```bash
bash sft/train.sh enable_vit          # train the LoRA   -> saves/enable_vit/
bash sft/export.sh enable_vit         # merge             -> saves/merged/enable_vit/
uv run pss serve saves/merged/enable_vit   # in another terminal: serve
bash sft/evaluate.sh enable_vit       # predict, analyse  -> outputs/enable_vit/
```

On a single 96 GB GPU each SFT stage takes 15–25 minutes and DPO about 3 minutes. To skip training, download the released LoRA adapters (see [`saves/`](saves/README.md)).

## Project layout

![Architecture](docs/images/architecture.svg)

The stage directories drive LLaMA-Factory (train / merge) and the [`pss`](#the-pss-command) command (serve / evaluate). Data, weights and run outputs live in runtime directories that git does not track.

```
park-slot-seer/
├── data/                 ① data: download, format conversion, manual corrections, augmentation
├── sft/                  ② the three SFT stages: configs, training, evaluation, bad-case mining, reference results
├── dpo/                  ③ DPO / KTO: hard-case mining, preference data, training, evaluation, reference results
├── eval/                 ④ cross-stage comparison, commercial baselines, conclusions
├── src/park_slot_seer/   shared library and the pss command
├── tests/                reproducibility tests for metrics, data and figures
├── docs/                 figures (with their generators) and Hub cards
│
├── data/parking/         runtime: the dataset, also LLaMA-Factory's dataset_dir
├── pretrained/           runtime: base model Qwen3-VL-2B-Instruct
├── saves/                runtime: LoRA adapters per stage; merged models in saves/merged/
└── outputs/              runtime: predictions, metrics and analyses from your own runs
```

Runtime directories keep their contents local; each holds a README describing what goes there and where it comes from.

**Stage names** — `lm` → `enable_vit` → `enable_vit_correct` → `dpo` / `kto` — are used in every path:

| Purpose | Path |
|---|---|
| training config | `sft/configs/<stage>.yaml`, `dpo/configs/<stage>.yaml` |
| LoRA adapter | `saves/<stage>/` |
| merged model | `saves/merged/<stage>/` |
| reference results (published) | `sft/results/<stage>/`, `dpo/results/<stage>/` |
| your own runs | `outputs/<stage>/` |

## The `pss` command

`pss` (**P**ark **S**lot **S**eer) is the project's command-line tool; its code is in [`src/park_slot_seer/`](src/park_slot_seer/README.md). It does the serving, prediction, scoring and analysis that every stage shares, and the scripts in `sft/` and `dpo/` call it.

| Command | What it does | GPU |
|---|---|---|
| `pss serve <model>` | serve a model with vLLM behind an OpenAI-compatible API (port 8000, model name `qwen3-2b`) | yes |
| `pss predict --data ... --output ...` | run the served model on a label file and score it | yes (`serve` first) |
| `pss evaluate <predictions>` | re-score saved predictions; `--gt` scores them against other labels | no |
| `pss analyze badcases\|errors <predictions>` | list bad cases for manual review / break errors down by type | no |
| `pss visualize <predictions>` | draw predicted and labelled boxes on the images | no |

`pss <command> --help` lists each command's options.

## Data and models

| Content | ModelScope | Hugging Face |
|---|---|---|
| Dataset: 3,000 images, labels, manual corrections, augmentations, DPO pairs | [likun758/park-slot-seer-data](https://modelscope.cn/datasets/likun758/park-slot-seer-data) | [timek/park-slot-seer-data](https://huggingface.co/datasets/timek/park-slot-seer-data) |
| Model: DPO stage, merged | [likun758/park-slot-seer-qwen3vl-2b](https://modelscope.cn/models/likun758/park-slot-seer-qwen3vl-2b) | [timek/park-slot-seer-qwen3vl-2b](https://huggingface.co/timek/park-slot-seer-qwen3vl-2b) |
| LoRA adapters, all stages | [likun758/park-slot-seer-lora](https://modelscope.cn/models/likun758/park-slot-seer-lora) | [timek/park-slot-seer-lora](https://huggingface.co/timek/park-slot-seer-lora) |

## Citation and license

If you use the code, data or models, please cite them as described in [CITATION.cff](CITATION.cff).

| Component | License |
|---|---|
| Code | [Apache-2.0](LICENSE) |
| Model | Apache-2.0, fine-tuned from [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) (Apache-2.0) |
| Dataset | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): attribution, non-commercial use |

The images in the dataset are not anonymised and may show licence plates or phone numbers. Do not use them to identify individuals or vehicles.
