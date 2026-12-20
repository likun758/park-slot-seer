"""The published numbers can be recomputed from the published files (no GPU, no dataset)."""

import hashlib
import json
import re
from pathlib import Path

import pytest

from park_slot_seer.io import load_json
from park_slot_seer.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
LOGS = sorted(p for d in ("sft/results", "dpo/results", "eval/results") for p in (ROOT / d).rglob("*.log"))


def _logged_counts(log: Path) -> list[tuple[int, int]]:
    text = log.read_text(encoding="utf-8").split("评估指标汇总")[-1]
    return [tuple(map(int, m)) for m in re.findall(r"\((\d+)/(\d+)\)", text)]


def test_all_logs_found():
    assert len(LOGS) == 14


@pytest.mark.parametrize("log", LOGS, ids=lambda p: str(p.relative_to(ROOT)))
def test_metrics_reproduce_published_logs(log):
    s = evaluate(load_json(log.with_suffix(".json"))).summary()
    counts = [(s["largest_box_correct"], s["n_images"])]
    for k in ("text", "detection", "end_to_end"):
        counts += [(s[k]["correct"], s[k]["n_pred"]), (s[k]["correct"], s[k]["n_gt"])]
    counts.append((s["exact_match"], s["n_images"]))
    assert counts == _logged_counts(log)


@pytest.mark.parametrize("report", sorted((ROOT / "sft/results").rglob("*_errors.json")), ids=lambda p: p.name)
def test_error_reports_reproduce(report):
    from park_slot_seer.analysis import analyze_errors

    assert analyze_errors(load_json(report.with_name(report.name.replace("_errors", "")))) == load_json(report)


def test_badcases_reproduce():
    from park_slot_seer.analysis import export_badcases

    mining = ROOT / "sft/results/enable_vit/mining"
    assert export_badcases([str(mining / f) for f in ("train.json", "train_cut.json", "train_perspective.json")]) \
        == load_json(mining / "badcases.json")
    for d in ("enable_vit", "enable_vit_correct"):
        for pred in (ROOT / "sft/results" / d).glob("test*.json"):
            if pred.stem.endswith(("_errors", "_badcases")):
                continue
            assert export_badcases([str(pred)]) == load_json(pred.with_name(pred.stem + "_badcases.json"))


def test_build_dpo_reproduces_released_pairs():
    import sys

    sys.path.insert(0, str(ROOT / "dpo"))
    from build_dpo_data import build

    items, n_hard, n_easy = build(str(ROOT / "dpo/results/mining"))
    assert (len(items), n_hard, n_easy) == (567, 155, 412)
    digest = hashlib.sha256(json.dumps(items, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    assert digest == "71c97f82f5d7607d5e07869d5bcf2bee21ed77620b98ed6fb594f2bc8acc91a4"  # train_dpo.json on the hub


def test_released_augmented_pairs_all_have_extra_predicted_slots():
    """Every augmented pair of the release has more predicted than labelled slots (the reversed filter)."""
    import sys

    sys.path.insert(0, str(ROOT / "dpo"))
    from build_dpo_data import build

    items, _, _ = build(str(ROOT / "dpo/results/mining"))
    augmented = [i for i in items if not i["images"][0].startswith("train_images/")]
    assert len(augmented) == 140
    assert all(len(json.loads(i["chosen"]["value"])) < len(json.loads(i["rejected"]["value"])) for i in augmented)


def test_build_dpo_intended_filter():
    import sys

    sys.path.insert(0, str(ROOT / "dpo"))
    from build_dpo_data import build

    items, n_hard, n_easy = build(str(ROOT / "dpo/results/mining"), augment_filter="intended")
    assert (len(items), n_hard, n_easy) == (469, 86, 383)
    for i in items:
        if not i["images"][0].startswith("train_images/"):
            assert len(json.loads(i["chosen"]["value"])) >= len(json.loads(i["rejected"]["value"]))


def test_summary_is_up_to_date():
    import sys

    sys.path.insert(0, str(ROOT / "eval"))
    from compare_stages import render

    assert (ROOT / "eval/results/summary.md").read_text(encoding="utf-8") == render()
