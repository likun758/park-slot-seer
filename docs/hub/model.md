---
license: apache-2.0
base_model: Qwen/Qwen3-VL-2B-Instruct
language:
- zh
pipeline_tag: image-text-to-text
library_name: transformers
tags:
- qwen3-vl
- parking
- ocr
- grounding
- dpo
---

# park-slot-seer-qwen3vl-2b

[Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) fine-tuned to find and read **parking-slot numbers** in photos of underground car parks. It is the stage-4 DPO model of [park-slot-seer](https://github.com/likun758/park-slot-seer) (LoRA SFT with the vision encoder unfrozen, then DPO on hard cases; the LoRA weights are merged in).

| Model | Largest-box accuracy (`test_correct.json`, 500 images) | End-to-end F1 |
|---|---|---|
| **this model** | **89.2** | 0.829 |
| SFT base (`enable_vit_correct`) | 88.4 | 0.822 |
| SFT with the vision encoder unfrozen (`enable_vit`) | 88.8 | 0.838 |
| Gemini-3-Flash-Preview (zero-shot) | 78.0 | 0.266 |
| Qwen3-VL-Plus (zero-shot) | 76.0 | 0.628 |

Compared image by image with its SFT base, this model fixes 4 test images and breaks none (McNemar p = 0.12): a consistent but not significant gain. It leads on largest-box accuracy only; `enable_vit` (available in `park-slot-seer-lora`) has the best end-to-end F1.

## Usage

The model expects this exact prompt and answers with JSON in 0-1000 coordinates:

```bash
vllm serve <this-repo> --served-model-name qwen3-2b --max-model-len 32768
# or, in the code repository: uv run pss serve <this-repo>
```

```python
import base64, requests
img = base64.b64encode(open("slot.jpg", "rb").read()).decode()
prompt = ('你是一个专业的车位号识别助手。请观察图片，输出车位号的位置与编号。'
          '输出json格式：[{"text_content": text, "bbox_2d": [x1, y1, x2, y2]}, '
          '{"text_content": text, "bbox_2d": [x1, y1, x2, y2]}]')
r = requests.post("http://localhost:8000/v1/chat/completions", json={
    "model": "qwen3-2b", "temperature": 0,
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}},
        {"type": "text", "text": prompt}]}]})
print(r.json()["choices"][0]["message"]["content"])
# [{"text_content": "G194", "bbox_2d": [477, 656, 623, 821]}]
```

To convert a box to pixels, multiply x by `width / 1000` and y by `height / 1000`.

## Training

The training data is `park-slot-seer-data` (2,500 images). The configurations are in the code repository: `sft/configs/enable_vit_correct.yaml`, then `dpo/configs/dpo.yaml` (lr 5e-6, 1 epoch, `pref_beta 0.1`, `pref_ftx 0.2`, label smoothing 0.01, vision encoder and projector unfrozen).

## Note

These weights were re-merged in November 2026 from the April 2026 DPO adapter (published in `park-slot-seer-lora`). The scores above were measured on the model merged in April; re-check them on your hardware with `bash dpo/evaluate.sh dpo` in the code repository.

## Limitations

The model was trained only on this domain (Chinese car parks, painted slot numbers) and the training data is small. Accuracy will drop on other camera set-ups or numbering styles.

Compared with its base it reports fewer slots (hallucinations 23 → 19, missed slots 26 → 31 on the test set). Part of this may come from a known issue in its preference data: 140 of the 567 pairs, built from augmented images, prefer an answer that omits a slot near the image border (see `dpo/README.md` in the code repository). The model may therefore miss slots that are partly cut off by the border.
