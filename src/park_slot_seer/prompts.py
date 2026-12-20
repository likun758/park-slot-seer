"""Prompts shared by data preparation, training data and inference.

The fine-tuned models were trained with ``USER_PROMPT`` exactly as written here;
changing it changes the model's input distribution.
"""

USER_PROMPT = (
    "你是一个专业的车位号识别助手。请观察图片，输出车位号的位置与编号。"
    '输出json格式：[{"text_content": text, "bbox_2d": [x1, y1, x2, y2]}, '
    '{"text_content": text, "bbox_2d": [x1, y1, x2, y2]}]'
)

# ShareGPT "human" turn used in the LLaMA-Factory training files.
SFT_HUMAN_TURN = "<image>" + USER_PROMPT

# Prompt used for the commercial-model baselines (see eval/baseline_commercial.py).
# It asks for a ``<bbox>`` string instead of ``bbox_2d``, which the baseline
# script converts back. Kept as-is so the published baseline numbers reproduce.
BASELINE_PROMPT = """你是一个专业的车位号识别助手。请观察图片，对于每个车位号，请提供其车位号号码和边界框。
格式严格按照：[{"text_content": text_content, "bbox": "<bbox>x1 y1 x2 y2</bbox>"}, {"text_content": text_content, "bbox": "<bbox>x1 y1 x2 y2</bbox>"}]
没有具体的车位号请输出：[]
"""
