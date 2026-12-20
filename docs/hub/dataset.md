---
license: cc-by-nc-4.0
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

> **License: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)** — non-commercial use with attribution.
> The images are **not anonymised**: licence plates, phone numbers and shop signs are visible. Do not use the data to identify individuals or vehicles.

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
| `train_dpo.json` | 427 preference pairs on the original training images (37 hard + 390 easy) for DPO/KTO |
| `dataset_info.json` | LLaMA-Factory dataset registry (`train_parking`, `train_parking_correct`, `train_parking_dpo`) |

Download into `data/parking/` of the code repository (`bash data/download.sh`), which is LLaMA-Factory's `dataset_dir`.

## Notes

- The released DPO / KTO models were trained on 567 pairs: the 427 in `train_dpo.json` plus 140 on augmented images. The augmented images behind those 140 pairs were not kept (the augmentation folders here were regenerated later), so they are left out. `dpo/build_dpo_data.py` in the code repository rebuilds both sets from the published mining predictions.
- The augmentation folders are consistent with their own JSON files. They were generated after the experiments, so they are not the images behind the augmented-set predictions published in the code repository.
- In `train_labels_with_bbox.json`, the path of `train_2025.jpg` was misspelt (`traini_2025.jpg`); it is fixed in this release.

## Format

```json
{"conversations": [{"from": "human", "value": "<image>你是一个专业的车位号识别助手。……"},
                   {"from": "gpt", "value": "[{\"text_content\": \"0-2570\", \"bbox_2d\": [562, 719, 667, 801]}]"}],
 "images": ["train_images/train_0000.jpg"]}
```
