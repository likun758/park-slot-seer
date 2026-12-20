"""Checks that need the dataset (bash data/download.sh); skipped without it.

Set PSS_DATA_DIR to use a dataset somewhere other than data/parking.
"""

import json
import os
import sys
from pathlib import Path

import pytest

from park_slot_seer.io import load_json

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PSS_DATA_DIR", ROOT / "data/parking"))
pytestmark = pytest.mark.skipif(not (DATA / "train_labels_with_bbox.json").exists(), reason=f"dataset not found in {DATA}")
sys.path.insert(0, str(ROOT / "data"))


@pytest.mark.parametrize("split,target", [("train", "train_sft.json"), ("test", "test.json")])
def test_prepare_sft_reproduces_release(split, target):
    from prepare_sft import convert

    assert convert(load_json(DATA / f"{split}_labels_with_bbox.json")) == load_json(DATA / target)


@pytest.mark.parametrize("split,src,target", [("train", "train_sft.json", "train_sft_correct.json"),
                                              ("test", "test.json", "test_correct.json")])
def test_corrections_reproduce_release(split, src, target):
    from apply_corrections import apply

    result, problems = apply(load_json(DATA / src), load_json(ROOT / f"data/corrections/{split}.json"))
    assert not problems
    assert result == load_json(DATA / target)


def test_dataset_registry_matches_git():
    assert json.loads((DATA / "dataset_info.json").read_text()) == load_json(ROOT / "data/dataset_info.json")
