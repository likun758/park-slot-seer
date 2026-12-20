---
license: other
license_name: tbd
language:
- zh
task_categories:
- image-text-to-text
- object-detection
tags:
- parking
- ocr
- grounding
- qwen3-vl
size_categories:
- 1K<n<10K
---

# park-slot-seer-data

Photos of underground car parks with **parking-slot number** labels: each painted slot number has its text and a bounding box (0-1000 normalised coordinates). The dataset was used to fine-tune Qwen3-VL-2B in [park-slot-seer](https://github.com/likun758/park-slot-seer).

> **License: to be decided by the author.** This repository is private for now.
> The images are **not anonymised**: licence plates, phone numbers and shop signs are visible.

| Split | Images | Labelled slots |
|---|---|---|
| train | 2,500 (501 without any number) | 2,742 |
| test | 500 (101 without any number) | 550 |

## Files

| Path | Content |
|---|---|
| `train_images/`, `test_images/` | the photos, resized to 952×532 (the originals were up to 4608×2592) |
| `*_labels_with_bbox.json` | raw labels: text, box, slot type, whether a car occupies the slot, capture category |
| `train_sft.json`, `test.json` | LLaMA-Factory ShareGPT format |
| `train_sft_correct.json`, `test_correct.json` | the same, with 31 / 13 labels fixed by hand (**use these**) |
| `corrections/train.json`, `corrections/test.json` | the 44 manual corrections (image, labels before and after, `add_missing` / `fix_text`); `data/apply_corrections.py` in the code repository rebuilds the `*_correct.json` files from them |
| `train_images_{cut,perspective}{,_correct}/` + `train_sft_{cut,perspective}{,_correct}.json` | crop / perspective augmentations of the training set |
| `train_dpo.json` | 567 preference pairs (155 hard + 412 easy) for DPO/KTO |
| `dataset_info.json` | LLaMA-Factory dataset registry (`train_parking`, `train_parking_correct`, `train_parking_dpo`) |

Download into `data/parking/` of the code repository (`bash data/download.sh`), which is LLaMA-Factory's `dataset_dir`.

## Known issues

- **The filter for augmented images in `train_dpo.json` is reversed.** When a slot is cut by the image border, the augmentation drops it from the label, although the model may still read it. Such records should have been excluded; instead, on augmented images only these records were kept. All 140 augmented pairs are of this kind (in 109 of the 118 hard ones the model read every labelled slot correctly and found one more), so they prefer an answer that omits a visible slot. `build_dpo_data.py --augment-filter intended` in the code repository implements the intended rule.
- The augmentation folders were **regenerated after the experiments** (2026-10-31) without a fixed seed. They are consistent with their own JSON files, but they are not the images behind the published augmented-set predictions. As a result, **140 of the 567 DPO pairs** (those whose image is under `train_images_cut/` or `train_images_perspective/`) do not match their images. The 427 pairs on `train_images/` are not affected by either issue. `dpo/results/mining/NOTE.md` in the code repository shows how to regenerate the pairs.
- `train_sft_perspective_correct.json` was generated from the labels *before* correction.
- In `train_labels_with_bbox.json`, the path of `train_2025.jpg` was misspelt (`traini_2025.jpg`); it is fixed in this release.

## Format

```json
{"conversations": [{"from": "human", "value": "<image>你是一个专业的车位号识别助手。……"},
                   {"from": "gpt", "value": "[{\"text_content\": \"0-2570\", \"bbox_2d\": [562, 719, 667, 801]}]"}],
 "images": ["train_images/train_0000.jpg"]}
```
