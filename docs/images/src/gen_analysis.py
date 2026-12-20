"""Generate the analysis diagrams in docs/images/ from the published results.

    uv run python docs/images/src/gen_analysis.py            # writes the four SVGs below
    uv run python docs/images/src/gen_analysis.py --out DIR  # somewhere else (used by the tests)

* data_cleaning.svg  how the stage-2 model's mistakes located the label errors
* dpo_data.svg       how the preference pairs are built (567 trained, 427 released)
* metrics.svg        what each metric counts, on one worked example
* paired.svg         per-image fixed / broken counts between stages

Every number is computed here from the files in */results/, so the figures cannot
drift from the data; tests/test_figures.py checks that the committed SVGs are current.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "dpo"), str(ROOT / "eval")]

import build_dpo_data as dpo_builder  # noqa: E402
from _svg import AMBER, BLUE, BODY, GREEN, INK, LINE, MUTED, ORANGE, PANEL, PURPLE, RED, SLATE, Svg  # noqa: E402
from compare_stages import paired  # noqa: E402

from park_slot_seer.analysis import is_badcase  # noqa: E402
from park_slot_seer.io import load_json  # noqa: E402
from park_slot_seer.metrics import Report, largest_box_correct  # noqa: E402


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def dropped_slot_reads(records: list[dict], original: Path) -> int:
    """Records whose extra predicted slots all appear in the original image's label.

    Augmentation drops a slot from the label when it is cut by the border; if the model
    still reads it, the "error" is a correct read of a real slot.
    """
    labels = {dpo_builder.image_id(r["image_path"]): {g["text_content"] for g in r["gt"]} for r in load_json(original)}
    n = 0
    for r in records:
        extra = {p["text_content"] for p in r["pred"]} - {g["text_content"] for g in r["gt"]}
        n += bool(extra) and extra <= labels[dpo_builder.image_id(r["image_path"])]
    return n


def acc(path: Path) -> float:
    records = load_json(path)
    return 100 * sum(largest_box_correct(r["gt"], r["pred"]) for r in records) / len(records)


# --------------------------------------------------------------------------- data cleaning
def data_cleaning(out: Path) -> None:
    mining = ROOT / "sft/results/enable_vit/mining"
    sources = [("训练集原图", "train.json"), ("crop 增强", "train_cut.json"), ("透视增强", "train_perspective.json")]
    rows = []
    for name, f in sources:
        records = load_json(mining / f)
        rows.append((name, len(records), acc(mining / f), sum(map(is_badcase, records))))
    bad = [r for _, f in sources for r in load_json(mining / f) if is_badcase(r)]
    n_bad_train = len(bad)
    assert n_bad_train == len(load_json(mining / "badcases.json"))
    originals = {dpo_builder.image_id(r["image_path"]) for r in bad}
    aug_bad = [r for r in bad if not r["image_path"].startswith("train_images/")]
    aug_dropped = dropped_slot_reads(aug_bad, mining / "train.json")
    test_path = ROOT / "sft/results/enable_vit/test.json"
    n_bad_test = len(load_json(ROOT / "sft/results/enable_vit/test_badcases.json"))
    corr = {s: load_json(ROOT / f"data/corrections/{s}.json") for s in ("train", "test")}
    kinds = {s: (sum(c["type"] == "add_missing" for c in v), sum(c["type"] == "fix_text" for c in v)) for s, v in corr.items()}
    covered = len({dpo_builder.image_id(c["image"]) for c in corr["train"]} & originals)

    svg = Svg(1080, 560, "数据清洗：用模型自己的错误找出错误标注",
              "stage 2（enable_vit）模型预测 → 面积最大的框读错的图片 → 人工逐张复核 → 只修正确实标错的")
    # column headers
    for x, t in [(40, "① 让模型预测"), (430, "② 收集 bad case"), (690, "③ 人工复核")]:
        svg.text(x, 108, t, 14, 700, INK)

    y0, h, gap = 126, 70, 14
    for i, (name, n, a, bad) in enumerate(rows):
        y = y0 + i * (h + gap)
        pal = BLUE if i == 0 else PURPLE
        svg.card(40, y, 330, h, pal)
        svg.text(56, y + 27, name, 13.5, 700, INK)
        svg.text(56, y + 50, f"{n} 张 · 最大框准确率 {a:.1f}%", 12, 400, BODY)
        svg.text(354, y + 27, f"{bad}", 18, 700, RED[0], "end")
        svg.text(354, y + 50, "bad case", 11, 400, MUTED, "end")
        svg.arrow(f"M370,{y + h / 2} C400,{y + h / 2} 400,{y0 + 1.5 * (h + gap) - gap / 2} 428,{y0 + 1.5 * (h + gap) - gap / 2}")
    # train memorisation note
    ny = y0 + 3 * (h + gap) + 4
    svg.rect(40, ny, 330, 76, fill=AMBER[2], stroke=AMBER[1], dash=True)
    svg.text(56, ny + 24, "为什么要用增强图？", 12.5, 700, AMBER[0])
    svg.text(56, ny + 44, f"模型在训练原图上已达 {rows[0][2]:.1f}%：它记住了图和标签，", 11.5, 400, BODY)
    svg.text(56, ny + 62, "错标也一起记住了。换成没见过的增强图，错标才会暴露。", 11.5, 400, BODY)

    # collected
    cy = y0 + 1.5 * (h + gap) - gap / 2
    svg.card(430, cy - 48, 230, 112, RED)
    svg.text(446, cy - 20, "训练集 bad case", 13.5, 700, INK)
    svg.text(446, cy + 14, f"{n_bad_train}", 30, 700, RED[0])
    svg.text(446 + 22 * len(str(n_bad_train)), cy + 14, " 张", 13, 400, BODY)
    svg.text(446, cy + 36, f"对应 {len(originals)} 张不同的原图", 11.5, 400, BODY)
    svg.text(446, cy + 54, "面积最大的框读错（不含整图未输出）", 10.5, 400, MUTED)
    svg.arrow(f"M660,{cy} H674 C682,{cy} 680,{cy - 118 + 38} 688,{cy - 118 + 38}")
    svg.arrow(f"M660,{cy} H688")

    # test branch
    ty = ny + 4
    svg.card(40 + 0, ty + 96, 330, 60, GREEN)
    svg.text(56, ty + 122, f"测试集 · {len(load_json(test_path))} 张 · 最大框准确率 {acc(test_path):.1f}%", 12.5, 600, INK)
    svg.text(56, ty + 142, "同一个模型，直接预测测试集", 11.5, 400, MUTED)
    svg.arrow(f"M370,{ty + 126} H428")
    svg.card(430, ty + 96, 230, 60, RED)
    svg.text(446, ty + 122, "测试集 bad case", 13.5, 700, INK)
    svg.text(644, ty + 132, f"{n_bad_test}", 22, 700, RED[0], "end")
    svg.arrow(f"M660,{ty + 126} H688")

    # review outcomes
    def outcome(y, title, lines, pal, dash=False):
        svg.rect(690, y, 360, 34 + 18 * len(lines), fill=pal[2], stroke=pal[1], dash=dash)
        svg.text(706, y + 22, title, 13, 700, pal[0])
        for j, s in enumerate(lines):
            svg.text(706, y + 42 + j * 18, s, 11.5, 400, BODY)

    n_tr, n_te = len(corr["train"]), len(corr["test"])
    outcome(cy - 118, f"标注确实错了 → 修正 {n_tr} 张", [
        f"补漏标 {kinds['train'][0]} · 改文本 {kinds['train'][1]}；{covered} 张在 bad case 中，",
        f"另 {n_tr - covered} 张不在清单里 · data/corrections/train.json"], GREEN)
    outcome(cy - 20, "其余：标注不改", [
        "· 模型真实读错：远景、斜视角、反光、喷涂磨损",
        f"· 不算错误：增强图上 {len(aug_bad)} 条中有 {aug_dropped} 条，多读出的",
        "  车位号就在原图标注里（被增强删掉的车位）"], SLATE, dash=True)
    outcome(ty + 96, f"测试集修正 {n_te} 张", [f"补漏标 {kinds['test'][0]} · 改文本 {kinds['test'][1]}"], GREEN)
    svg.text(690, cy + 110, f"{n_bad_train} 个候选（{len(originals)} 张原图）最终只修正了 {n_tr} 张：", 12, 600, AMBER[0])
    svg.text(690, cy + 130, "错标是少数，清洗能带来的收益有限。", 12, 600, AMBER[0])
    svg.save(out / "data_cleaning.svg")


# --------------------------------------------------------------------------- DPO data
def dpo_data(out: Path) -> None:
    mining = ROOT / "dpo/results/mining"
    hard_files = [str(mining / f) for f in dpo_builder.HARD_FILES]
    items, n_hard, n_easy = quiet(dpo_builder.build, str(mining))
    rel, rel_h, rel_e = quiet(dpo_builder.build, str(mining), original_images_only=True)
    hard = quiet(dpo_builder.hard_cases, hard_files)
    hard_paths = {r["image_path"] for r in hard}
    count = {}
    for i in items:
        key = (i["images"][0].split("/")[0], "hard" if i["images"][0] in hard_paths else "easy")
        count[key] = count.get(key, 0) + 1
    accs = {f: acc(mining / f) for f in dpo_builder.EASY_FILES}
    persp_bad = [r for r in load_json(mining / "train_perspective_correct.json") if is_badcase(r)]
    more = sum(len(r["gt"]) < len(r["pred"]) for r in persp_bad)
    persp_hard = [r for r in hard if "perspective" in r["image_path"]]
    dropped = dropped_slot_reads(persp_hard, mining / "train_correct.json")
    labels = {dpo_builder.image_id(r["image_path"]): {g["text_content"] for g in r["gt"]}
              for r in load_json(mining / "train_correct.json")}
    genuine = sum(not ({p["text_content"] for p in r["pred"]} - {g["text_content"] for g in r["gt"]})
                  & labels[dpo_builder.image_id(r["image_path"])] for r in persp_hard)
    mixed = len(persp_hard) - dropped - genuine

    svg = Svg(1080, 600, "DPO 偏好数据：怎么构建",
              "chosen = 标注；rejected = stage 3 模型的回答。难样本 = 面积最大的框读错的图片；简单样本 = 读对的图片")

    # ---- left: sources -> training pairs -> released pairs
    tx, tw = 20, 620
    svg.text(tx + 8, 116, "每个来源贡献的偏好对", 14, 700, INK)
    cols = [(tx, "来源（stage 3 的预测）"), (tx + 300, "训练用"), (tx + 470, "发布")]
    hy = 134
    svg.rect(tx, hy, tw, 40, fill=PANEL, stroke=LINE)
    for x, t in cols:
        svg.text(x + 14, hy + 26, t, 12.5, 700, INK)
    rows = [
        ("修正后训练集原图", f"train_correct · {accs['train_correct.json']:.1f}%", "train_images", True, None),
        ("透视增强", f"train_perspective_correct · {accs['train_perspective_correct.json']:.1f}%",
         "train_images_perspective", True, f"最大框读错 {len(persp_bad)} 条，用其中预测比标注多的 {more} 条"),
        ("crop 增强", f"train_cut_correct · {accs['train_cut_correct.json']:.1f}%", "train_images_cut", False,
         "难样本不使用（实验中掉点）"),
    ]
    ry = hy + 40
    for name, sub, folder, use_hard, note in rows:
        h = 86 if note else 66
        svg.rect(tx, ry, tw, h, fill="#FFFFFF", stroke=LINE)
        svg.text(tx + 14, ry + 26, name, 13, 700, INK)
        svg.text(tx + 14, ry + 46, sub, 10.5, 400, MUTED, mono=True)
        if note:
            svg.text(tx + 14, ry + 68, note, 11, 400, MUTED)
        hard_n = count.get((folder, "hard")) if use_hard else None
        svg.text(cols[1][0] + 14, ry + 26, f"难 {hard_n}" if hard_n is not None else "难 —", 13, 700, INK)
        svg.text(cols[1][0] + 14, ry + 46, f"简单 {count.get((folder, 'easy'), 0)}", 12.5, 600, BODY)
        original = folder == "train_images"
        svg.text(cols[2][0] + 14, ry + 26, "✓ 发布" if original else "不发布", 13, 700, GREEN[0] if original else MUTED)
        if not original:
            svg.text(cols[2][0] + 14, ry + 46, "增强图片没有保留", 11, 400, MUTED)
        ry += h
    svg.rect(tx, ry, tw, 74, fill=PANEL, stroke=LINE)
    svg.text(tx + 14, ry + 28, "合计", 13.5, 700, INK)
    svg.text(tx + 14, ry + 48, "按 4 位图片编号去重；简单样本抽 500 条，", 10.5, 400, MUTED)
    svg.text(tx + 14, ry + 64, "再去掉两边都为空的", 10.5, 400, MUTED)
    svg.text(cols[1][0] + 14, ry + 30, f"{n_hard + n_easy} 对", 16, 700, INK)
    svg.text(cols[1][0] + 14, ry + 52, f"{n_hard} + {n_easy} ≈ 1:{n_easy / n_hard:.1f}", 11.5, 400, BODY)
    svg.text(cols[2][0] + 14, ry + 30, f"{rel_h + rel_e} 对", 16, 700, GREEN[0])
    svg.text(cols[2][0] + 14, ry + 52, f"{rel_h} + {rel_e}", 11.5, 400, BODY)
    ry += 74
    svg.text(tx + 8, ry + 28, f"发布的 DPO / KTO 模型是用这 {n_hard + n_easy} 对训练的；数据集里的 train_dpo.json", 11.5, 400, BODY)
    svg.text(tx + 8, ry + 46, f"只包含原图上的 {rel_h + rel_e} 对（build_dpo_data.py --original-images-only）。", 11.5, 400, BODY)

    # ---- right: what the augmented hard cases are
    px, pw = 660, 400
    svg.rect(px, 88, pw, 494, fill=PANEL, stroke=None, rx=12)
    svg.text(px + 18, 116, f"透视增强上的 {len(persp_hard)} 条难样本", 14, 700, INK)
    svg.text(px + 18, 136, "模型多读出的车位号，在原图标注里吗？", 11.5, 400, MUTED)
    ix, iy, iw, ih = px + 18, 152, pw - 36, 150
    svg.rect(ix, iy, iw, ih, fill="#E2E8F0", stroke="#94A3B8", rx=4)
    for k in range(4):
        svg.line(ix + 20 + k * 85, iy + ih, ix + 70 + k * 80, iy + 50, "#CBD5E1", 6)

    def slot(x, y, w, h, name, pal, dash=False, size=13):
        svg.rect(x, y, w, h, fill="#FFFFFF", stroke=pal[0], rx=3, dash=dash, width=2, opacity=0.9)
        svg.text(x + w / 2, y + h / 2 + 5, name, size, 700, INK, "middle", mono=True)

    slot(ix + 40, iy + 80, 110, 46, "G194", GREEN)
    slot(ix + 175, iy + 66, 84, 36, "G195", GREEN)
    slot(ix + iw - 40, iy + 40, 40, 28, "G19", AMBER, dash=True, size=12)
    svg.text(ix + iw - 46, iy + 34, "被边缘切掉，从标注中删除", 11, 600, AMBER[0], "end")

    def bucket(y, n, title, lines, pal):
        svg.rect(ix, y, iw, 38 + 18 * len(lines), fill=pal[2], stroke=pal[1])
        svg.text(ix + 14, y + 24, title, 12.5, 700, pal[0])
        svg.text(ix + iw - 14, y + 24, f"{n} 条", 15, 700, pal[0], "end")
        for j, t in enumerate(lines):
            svg.text(ix + 14, y + 44 + j * 18, t, 11.5, 400, BODY)

    by = iy + ih + 16
    bucket(by, dropped, "在原图标注里：读对了被删掉的车位", [
        "chosen（标注）少了这个车位，rejected 其实是对的，",
        "这类偏好对倾向于少报一个真实存在的车位。"], AMBER)
    bucket(by + 90, genuine, "不在原图标注里：模型的真实错误", [
        "多读出的编号原图里没有：幻觉或误读，", "是合理的难样本。"], GREEN)
    svg.text(ix, by + 198, f"另有 {mixed} 条两种情况都有。", 11.5, 400, MUTED)
    svg.text(ix, by + 224, "这些样本都不在发布的 train_dpo.json 里，但参与了", 11.5, 400, BODY)
    svg.text(ix, by + 242, "发布模型的训练：DPO 漏检增加，可能部分来自前一类。", 11.5, 400, BODY)
    svg.save(out / "dpo_data.svg")


# --------------------------------------------------------------------------- metrics
def metrics(out: Path) -> None:
    gt = [{"text_content": "G194", "bbox_2d": [180, 450, 520, 800]},
          {"text_content": "G195", "bbox_2d": [600, 380, 800, 560]}]
    pred = [{"text_content": "G194", "bbox_2d": [190, 460, 530, 790]},
            {"text_content": "G196", "bbox_2d": [610, 390, 790, 570]},
            {"text_content": "G197", "bbox_2d": [840, 300, 960, 380]}]
    report = Report()
    report.add(gt, pred)
    s = report.summary()

    def frac(part):
        return f"{part['correct']}/{part['n_pred']}", f"{part['correct']}/{part['n_gt']}"

    text_p, text_r = frac(s["text"])
    det_p, det_r = frac(s["detection"])
    e2e_p, e2e_r = frac(s["end_to_end"])

    svg = Svg(1080, 520, "评测指标：在一张图上怎么算",
              "坐标归一化到 0–1000。整个测试集是先把计数累加，再算 P / R / F1，不是逐图平均")
    ix, iy, iw, ih = 28, 96, 420, 300
    svg.rect(ix, iy, iw, ih, fill="#E2E8F0", stroke="#94A3B8", rx=4)
    sx, sy = iw / 1000, ih / 1000

    def box(b, color, dash, name, label_above=True):
        x, y, w, h = ix + b[0] * sx, iy + b[1] * sy, (b[2] - b[0]) * sx, (b[3] - b[1]) * sy
        svg.rect(x, y, w, h, fill="none", stroke=color, rx=2, dash=dash, width=2)
        ly = y - 6 if label_above else y + h + 15
        svg.text(x + (0 if label_above else w), ly, name, 12, 700, color, "start" if label_above else "end", mono=True)

    box(gt[0]["bbox_2d"], GREEN[0], False, "真值 A  G194")
    box(gt[1]["bbox_2d"], GREEN[0], False, "真值 B  G195")
    box(pred[0]["bbox_2d"], PURPLE[0], True, "P1 G194", label_above=False)
    box(pred[1]["bbox_2d"], PURPLE[0], True, "P2 G196", label_above=False)
    box(pred[2]["bbox_2d"], PURPLE[0], True, "P3 G197")
    ly = iy + ih + 26
    svg.line(ix, ly - 4, ix + 24, ly - 4, GREEN[0], 2)
    svg.text(ix + 30, ly, "真值", 11.5, 400, BODY)
    svg.add(f'<line x1="{ix + 80}" y1="{ly - 4}" x2="{ix + 104}" y2="{ly - 4}" stroke="{PURPLE[0]}" '
            f'stroke-width="2" stroke-dasharray="5 3"/>')
    svg.text(ix + 110, ly, "模型预测", 11.5, 400, BODY)
    svg.text(ix, ly + 26, "P1 最大，框和文本都对；P2 框对、文本错；P3 是凭空多出来的。", 11.5, 400, MUTED)

    tx, tw = 470, 584
    rows = [
        ("最大框准确率（主指标）", "面积最大的预测框（P1）文本是否属于真值", "正确" if largest_box_correct(gt, pred) else "错误",
         "图片级：一张图只看离车最近、最大的那个车位"),
        ("文本 P / R", "预测文本出现在真值中：P1 ✓ P2 ✗ P3 ✗", f"P {text_p} · R {text_r}", "不做一一匹配，不看框"),
        ("检测 P / R", "与任一真值框 IoU ≥ 0.5：P1 ✓ P2 ✓ P3 ✗", f"P {det_p} · R {det_r}", "不做一一匹配，不看文本"),
        ("端到端 P / R", "一一匹配，IoU ≥ 0.5 且文本完全相同：P1↔A", f"P {e2e_p} · R {e2e_r}", "最严格的框级指标"),
        ("整图全对", "预测与真值恰好一一配对", "是" if s["exact_match"] else "否", "图片级"),
    ]
    y = 96
    svg.rect(tx, y, tw, 34, fill=PANEL, stroke=LINE, rx=8)
    for x, t in [(tx + 14, "指标"), (tx + 190, "这张图上"), (tx + tw - 14, "结果")]:
        svg.text(x, y + 22, t, 12, 700, INK, "end" if x > tx + 400 else "start")
    y += 34
    for k, (name, how, result, note) in enumerate(rows):
        h = 58
        svg.rect(tx, y, tw, h, fill=ORANGE[2] if k == 0 else "#FFFFFF", stroke=ORANGE[1] if k == 0 else LINE, rx=8)
        svg.text(tx + 14, y + 25, name, 12.5, 700, INK)
        svg.text(tx + 190, y + 25, how, 11.5, 400, BODY)
        svg.text(tx + 190, y + 44, note, 10.5, 400, MUTED)
        svg.text(tx + tw - 14, y + 25, result, 12.5, 700, GREEN[0] if result in ("正确", "是") else INK, "end", mono=True)
        y += h + 6
    svg.text(tx, y + 14, "文本和检测的 R 用“正确的预测数 / 真值数”计算，同一文本重复预测会重复计数。", 11, 400, MUTED)
    svg.save(out / "metrics.svg")


# --------------------------------------------------------------------------- paired comparison
def paired_fig(out: Path) -> None:
    rows = quiet(paired)
    svg = Svg(1080, 120 + 62 * len(rows) + 70, "逐图对比：每一步到底改对了几张、改错了几张",
              "同一批 500 张测试图（test_correct 标签），只看最大框准确率结果发生变化的图片")
    cx, scale, top = 600, 3.4, 116
    svg.text(cx - 12, top - 8, "← 改错（之前对、之后错）", 12, 700, RED[0], "end")
    svg.text(cx + 12, top - 8, "改对（之前错、之后对）→", 12, 700, GREEN[0])
    svg.text(1040, top - 8, "McNemar p", 12, 700, INK, "end")
    for k, r in enumerate(rows):
        y = top + 12 + k * 62
        svg.rect(20, y, 1040, 52, fill=PANEL if k % 2 == 0 else "#FFFFFF", stroke=None, rx=8)
        svg.text(36, y + 22, f"{r['from']} → {r['to']}", 12.5, 700, INK, mono=True)
        svg.text(36, y + 41, f"{r['acc_from'] * 100:.1f} → {r['acc_to'] * 100:.1f}，净变化 "
                             f"{len(r['fixed']) - len(r['broken']):+d} 张", 11.5, 400, MUTED)
        nb, nf = len(r["broken"]), len(r["fixed"])
        svg.rect(cx - nb * scale, y + 14, nb * scale, 24, fill=RED[1], stroke=None, rx=4)
        svg.rect(cx, y + 14, nf * scale, 24, fill=GREEN[1], stroke=None, rx=4)
        svg.text(cx - nb * scale - 8, y + 31, str(nb), 12.5, 700, RED[0], "end")
        svg.text(cx + nf * scale + 8, y + 31, str(nf), 12.5, 700, GREEN[0])
        sig = r["p"] < 0.05
        p = "< 0.001" if r["p"] < 0.001 else f"{r['p']:.2f}"
        svg.text(1040, y + 31, p, 13, 700, GREEN[0] if sig else MUTED, "end", mono=True)
    svg.line(cx, top, cx, top + 12 + 62 * len(rows), LINE, 1.5)
    fy = top + 22 + 62 * len(rows)
    svg.text(36, fy + 16, "p < 0.05 才算显著。只有解冻视觉编码器是确定的提升；DPO / KTO 对基座是“只改对、几乎不改错”，"
                          "方向一致但样本太少，不显著。", 11.5, 400, BODY)
    retrain = next(r for r in rows if (r["from"], r["to"]) == ("enable_vit", "enable_vit_correct"))
    flips = len(retrain["fixed"]) + len(retrain["broken"])
    svg.text(36, fy + 36, f"enable_vit → enable_vit_correct 只换了训练标签，就有 {flips} 张图的结果翻转，"
                          "说明单次训练本身的波动不小（所有模型都只训练了一次）。", 11.5, 400, BODY)
    svg.save(out / "paired.svg")


FIGURES = {"data_cleaning": data_cleaning, "dpo_data": dpo_data, "metrics": metrics, "paired": paired_fig}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "docs/images"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in FIGURES.items():
        fn(out)
        print(f"wrote {out / name}.svg")


if __name__ == "__main__":
    main()
