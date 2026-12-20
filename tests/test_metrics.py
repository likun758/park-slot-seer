import pytest

from park_slot_seer.io import extract_json_array
from park_slot_seer.metrics import evaluate, iou, largest_box_correct, largest_text


def slot(text, box):
    return {"text_content": text, "bbox_2d": box}


def test_iou():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [10, 10, 20, 20]) == 0.0
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50 / 150)


def test_largest_box():
    pred = [slot("A1", [0, 0, 10, 10]), slot("B2", [0, 0, 50, 50])]
    assert largest_text(pred) == "B2"
    assert largest_box_correct([slot("B2", [0, 0, 1, 1])], pred)
    assert not largest_box_correct([slot("A1", [0, 0, 1, 1])], pred)
    assert largest_box_correct([], [])  # negative image, nothing predicted
    assert not largest_box_correct([slot("A1", [0, 0, 1, 1])], [])


def test_end_to_end_is_one_to_one():
    gt = [slot("A1", [0, 0, 10, 10])]
    pred = [slot("A1", [0, 0, 10, 10]), slot("A1", [0, 0, 10, 10])]
    s = evaluate([{"gt": gt, "pred": pred}]).summary()
    assert s["end_to_end"]["correct"] == 1
    assert s["text"]["correct"] == 2  # text metric is not one-to-one (as in the original reports)
    assert s["exact_match"] == 0


def test_extract_json_array():
    assert extract_json_array('[{"text_content": "A1", "bbox_2d": [1, 2, 3, 4]}]')[0]["text_content"] == "A1"
    assert extract_json_array('sure: [{"text_content": "A1"}] done')[0]["text_content"] == "A1"
    assert extract_json_array("no json") == []


def test_cli_dispatch(capsys):
    from park_slot_seer.cli import main

    main(["serve", "saves/merged/dpo", "--dry-run"])
    assert "--served-model-name qwen3-2b" in capsys.readouterr().out
