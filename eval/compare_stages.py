"""Compare every stage and the commercial baselines on the same test labels.

    uv run python eval/compare_stages.py                  # published results -> eval/results/summary.md
    uv run python eval/compare_stages.py --runs outputs   # your own runs (outputs/<stage>/test_correct.json)

Each model is scored against both label versions of the test set, so stages that
were originally evaluated on different labels become comparable:

* ``test``: the labels as delivered;
* ``test_correct``: after 13 labels were fixed by hand (data/corrections/test.json).

Both label sets are read from the published prediction files (their ``gt`` field),
so no dataset download is needed.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

from park_slot_seer.evaluate import label_map, relabel
from park_slot_seer.io import load_json
from park_slot_seer.metrics import evaluate, largest_box_correct

ROOT = Path(__file__).resolve().parents[1]
TEST_LABELS = ROOT / "sft/results/lm/test.json"
TEST_CORRECT_LABELS = ROOT / "sft/results/enable_vit_correct/test_correct.json"

# (row label, stage name, published prediction file)
MODELS = [
    ("1 SFT, LM only", "lm", "sft/results/lm/test.json"),
    ("2 SFT + unfrozen ViT", "enable_vit", "sft/results/enable_vit/test.json"),
    ("3 SFT + ViT + corrected train labels", "enable_vit_correct", "sft/results/enable_vit_correct/test_correct.json"),
    ("4a DPO (on 3)", "dpo", "dpo/results/dpo/test_correct.json"),
    ("4b KTO (on 3)", "kto", "dpo/results/kto/test_correct.json"),
    ("Qwen3-VL-Plus, zero-shot", None, "eval/results/baselines/qwen.json"),
    ("Doubao-Seed-2.0-Lite, zero-shot", None, "eval/results/baselines/doubao.json"),
    ("Gemini-3-Flash-Preview, zero-shot", None, "eval/results/baselines/gemini.json"),
]


def score(path: str | os.PathLike, labels: dict) -> dict:
    return evaluate(relabel(load_json(path), labels)).summary()


def table(runs: str | None = None) -> str:
    labels = {"test": label_map(str(TEST_LABELS)), "test_correct": label_map(str(TEST_CORRECT_LABELS))}
    rows = [
        "| Model | Largest-box acc. (`test`) | Largest-box acc. (`test_correct`) | Text F1 | Det. F1 | E2E F1 | Exact match |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, stage, published in MODELS:
        path = ROOT / published
        if runs and stage:
            path = Path(runs) / stage / "test_correct.json"
            if not path.exists():
                continue
        a = score(path, labels["test"])
        b = score(path, labels["test_correct"])
        rows.append(
            f"| {name} | {a['largest_box_accuracy'] * 100:.1f} | **{b['largest_box_accuracy'] * 100:.1f}** "
            f"| {b['text']['f1']:.3f} | {b['detection']['f1']:.3f} | {b['end_to_end']['f1']:.3f} "
            f"| {b['exact_match_rate'] * 100:.1f} |"
        )
    return "\n".join(rows)


# (from, to) stage pairs for the paired comparison
PAIRS = [("lm", "enable_vit"), ("enable_vit", "enable_vit_correct"), ("enable_vit_correct", "dpo"),
         ("enable_vit_correct", "kto"), ("enable_vit", "dpo"), ("dpo", "kto")]


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for b and c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def per_image(path: str | os.PathLike, labels: dict) -> dict[str, bool]:
    return {os.path.basename(r["image_path"]): largest_box_correct(r["gt"], r["pred"])
            for r in relabel(load_json(path), labels)}


def paired(runs: str | None = None) -> list[dict]:
    """Per-image comparison of consecutive stages on the ``test_correct`` labels."""
    labels = label_map(str(TEST_CORRECT_LABELS))
    paths = {stage: ROOT / published for _, stage, published in MODELS if stage}
    if runs:
        paths = {s: Path(runs) / s / "test_correct.json" for s in paths if (Path(runs) / s / "test_correct.json").exists()}
    out = []
    for a, b in PAIRS:
        if a not in paths or b not in paths:
            continue
        x, y = per_image(paths[a], labels), per_image(paths[b], labels)
        fixed = sorted(k for k in x if y[k] and not x[k])
        broken = sorted(k for k in x if x[k] and not y[k])
        out.append({"from": a, "to": b, "acc_from": sum(x.values()) / len(x), "acc_to": sum(y.values()) / len(y),
                    "fixed": fixed, "broken": broken, "p": mcnemar_p(len(fixed), len(broken))})
    return out


def paired_table(runs: str | None = None) -> str:
    rows = ["| From → to | Acc. | Fixed | Broken | McNemar p |", "|---|---|---|---|---|"]
    for r in paired(runs):
        p = "< 0.001" if r["p"] < 0.001 else f"{r['p']:.2f}"
        rows.append(f"| `{r['from']}` → `{r['to']}` | {r['acc_from'] * 100:.1f} → {r['acc_to'] * 100:.1f} "
                    f"| {len(r['fixed'])} | {len(r['broken'])} | {p} |")
    return "\n".join(rows)


def retrain_note(runs: str | None = None) -> str:
    r = next((r for r in paired(runs) if (r["from"], r["to"]) == ("enable_vit", "enable_vit_correct")), None)
    if r is None:
        return ""
    return (f"\n- Every model was trained once (one seed). Retraining with corrected labels\n"
            f"  (`enable_vit` → `enable_vit_correct`) changed the result on {len(r['fixed']) + len(r['broken'])} images "
            f"for a net change of {len(r['fixed']) - len(r['broken']):+d},\n"
            f"  which shows how much a single retraining moves individual predictions.\n")


def render(runs: str | None = None) -> str:
    n = 500
    se = math.sqrt(0.89 * 0.11 / n) * 100
    return f"""# Stage comparison

Generated by `eval/compare_stages.py`{f" from `{runs}`" if runs else " from the published results"}. 500 test images;
F1 and exact-match columns use the `test_correct` labels.

{table(runs)}

- One image is 0.2 pp; the standard error of a single accuracy near 89 % is about ±{se:.1f} pp.
- Box-level metrics of the zero-shot baselines are only indicative: they were prompted
  with a different output format (see `eval/baseline_commercial.py`).

## Paired comparison (largest-box accuracy, `test_correct`)

Two models are scored on the same 500 images, so the fair test looks at the images
whose result changed: *fixed* = wrong before, right after; *broken* = the reverse.

{paired_table(runs)}
{retrain_note(runs)}"""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", help="directory with <stage>/test_correct.json from your own runs (e.g. outputs)")
    ap.add_argument("--output", help="markdown file to write (default: eval/results/summary.md for published results)")
    args = ap.parse_args(argv)

    text = render(args.runs)
    print(text)
    output = args.output or (None if args.runs else ROOT / "eval/results/summary.md")
    if output:
        Path(output).write_text(text, encoding="utf-8")
        print(f"-> {output}")


if __name__ == "__main__":
    main()
