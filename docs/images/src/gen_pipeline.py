"""Generate docs/images/pipeline.svg (light theme). All numbers are read from */results/.

    uv run python docs/images/src/gen_pipeline.py docs/images/pipeline.svg
"""
import contextlib
import io
import sys
from pathlib import Path
from xml.sax.saxutils import escape as esc

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "dpo"), str(ROOT / "eval"), str(Path(__file__).resolve().parent)]
import build_dpo_data  # noqa: E402
from compare_stages import MODELS, TEST_CORRECT_LABELS, paired, score  # noqa: E402

from park_slot_seer.evaluate import label_map  # noqa: E402
from park_slot_seer.io import load_json  # noqa: E402

OUT = sys.argv[1]
_labels = label_map(str(TEST_CORRECT_LABELS))
ACC = {stage or name: score(ROOT / path, _labels)["largest_box_accuracy"] * 100 for name, stage, path in MODELS}
with contextlib.redirect_stdout(io.StringIO()):
    _, N_HARD, N_EASY = build_dpo_data.build(str(ROOT / "dpo/results/mining"))
    _REL, _, _ = build_dpo_data.build(str(ROOT / "dpo/results/mining"), original_images_only=True)
    _PERSP_HARD = [r for r in build_dpo_data.hard_cases([str(ROOT / "dpo/results/mining" / f) for f in build_dpo_data.HARD_FILES])
                   if "perspective" in r["image_path"]]
    PAIR = next(r for r in paired() if (r["from"], r["to"]) == ("enable_vit_correct", "dpo"))
from gen_analysis import dropped_slot_reads  # noqa: E402

N_RELEASED = len(_REL)
N_DROPPED = dropped_slot_reads(_PERSP_HARD, ROOT / "dpo/results/mining/train_correct.json")
N_CORR = {s: len(load_json(ROOT / f"data/corrections/{s}.json")) for s in ("train", "test")}
N_BAD = len(load_json(ROOT / "sft/results/enable_vit/mining/badcases.json"))


def err_counts(path):
    c = load_json(ROOT / path)["error_type_counts"]
    return c.get("无中生有", 0), c.get("漏检", 0)


HALL_BASE, MISS_BASE = err_counts("sft/results/enable_vit_correct/test_correct_errors.json")
HALL_DPO, MISS_DPO = err_counts("dpo/results/dpo/test_correct_errors.json")
BASELINE = {n.split(",")[0]: ACC[n] for n, stage, _ in MODELS if not stage}
QWEN, DOUBAO, GEMINI = (BASELINE[k] for k in ("Qwen3-VL-Plus", "Doubao-Seed-2.0-Lite", "Gemini-3-Flash-Preview"))
W, H = 1080, 1010
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Hiragino Sans GB','Microsoft YaHei','Noto Sans CJK SC',sans-serif"
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,'PingFang SC','Microsoft YaHei',monospace"

LANES = {  # key: (x, title, sub, panel fill, accent, node stroke, badge fill)
    "data": (20, "① data/", "转换 · 增强 · 修正", "#EFF6FF", "#1D4ED8", "#93C5FD", "#DBEAFE"),
    "sft": (285, "② sft/", "SFT 三个阶段", "#ECFDF5", "#047857", "#6EE7B7", "#D1FAE5"),
    "dpo": (550, "③ dpo/", "难样本偏好优化", "#F5F3FF", "#6D28D9", "#C4B5FD", "#EDE9FE"),
    "eval": (815, "④ eval/", "整体评测与对比", "#FFF7ED", "#C2410C", "#FDBA74", "#FFEDD5"),
}
LANE_W = 245
ROW = {i: 175 + (i - 1) * 95 for i in range(1, 9)}  # row centres
NW, NH = 215, 66
PANEL_TOP, PANEL_BOTTOM = 92, 880

out = []
add = out.append


def cx(lane):
    return LANES[lane][0] + LANE_W / 2


def text(x, y, s, size=12, weight=400, fill="#334155", anchor="middle", mono=False, extra=""):
    add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
        f'text-anchor="{anchor}" font-family="{MONO if mono else FONT}"{extra}>{esc(s)}</text>')


def node(lane, row, title, lines, badge=None, manual=False, mono_title=True):
    x0, y0 = cx(lane) - NW / 2, ROW[row] - NH / 2
    accent, stroke, bfill = LANES[lane][4], LANES[lane][5], LANES[lane][6]
    if manual:
        stroke, accent = "#F59E0B", "#B45309"
        add(f'<rect x="{x0}" y="{y0}" width="{NW}" height="{NH}" rx="10" fill="#FFFBEB" stroke="{stroke}" stroke-width="1.5" stroke-dasharray="5 3"/>')
    else:
        add(f'<rect x="{x0}" y="{y0}" width="{NW}" height="{NH}" rx="10" fill="#FFFFFF" stroke="{stroke}" stroke-width="1.5" filter="url(#shadow)"/>')
    ty = y0 + 24 if len(lines) == 1 else y0 + 20
    tx = x0 + 14
    text(tx, ty, title, 14 if len(title) <= 15 else 12.5, 600, "#0F172A", "start", mono=mono_title)
    if badge:
        bw = 42
        add(f'<rect x="{x0 + NW - bw - 10}" y="{ty - 15}" width="{bw}" height="21" rx="10.5" fill="{bfill}"/>')
        text(x0 + NW - bw / 2 - 10, ty, badge, 12.5, 700, accent)
    for i, line in enumerate(lines):
        text(tx, ty + 20 + i * 17, line, 12, 400, "#475569", "start")


def arrow(d, label=None, lx=0, ly=0, color="#64748B", dashed=False, anchor="middle", lcolor="#475569"):
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.6"{dash} marker-end="url(#arrow{"Amber" if color == "#D97706" else ""})"/>')
    if label:
        w = sum(12 if ord(c) > 255 else 6.6 for c in label) + 10
        x = lx - w / 2 if anchor == "middle" else lx - 5
        add(f'<rect x="{x:.1f}" y="{ly - 13}" width="{w:.1f}" height="18" rx="4" fill="#FFFFFF" fill-opacity="0.92"/>')
        text(lx if anchor == "middle" else lx, ly, label, 11.5, 500, lcolor, anchor)


# ------------------------------------------------------------------ canvas
add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
add("""<defs>
  <filter id="shadow" x="-5%" y="-5%" width="110%" height="125%"><feDropShadow dx="0" dy="1" stdDeviation="1.2" flood-color="#0F172A" flood-opacity="0.08"/></filter>
  <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#64748B"/></marker>
  <marker id="arrowAmber" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#D97706"/></marker>
</defs>""")
add(f'<rect width="{W}" height="{H}" rx="14" fill="#FFFFFF" stroke="#E2E8F0"/>')
text(28, 42, "核心流程：用模型自己的错误清洗标注 → SFT → 难样本 DPO/KTO", 20, 700, "#0F172A", "start")
text(28, 66, "从左到右是目录（谁负责），从上到下是时间顺序（先做什么）", 12.5, 400, "#64748B", "start")

# legend
lx = 742
add(f'<line x1="{lx}" y1="36" x2="{lx + 26}" y2="36" stroke="#64748B" stroke-width="1.6" marker-end="url(#arrow)"/>')
text(lx + 32, 40, "数据 / 模型流向", 11.5, 400, "#475569", "start")
add(f'<rect x="{lx + 130}" y="27" width="22" height="16" rx="4" fill="#FFFBEB" stroke="#F59E0B" stroke-dasharray="4 2"/>')
text(lx + 158, 40, "人工环节", 11.5, 400, "#475569", "start")
add(f'<rect x="{lx}" y="51" width="34" height="17" rx="8.5" fill="#E2E8F0"/>')
text(lx + 17, 63.5, "88.8", 11, 700, "#334155")
text(lx + 40, 64, "最大框准确率（test_correct，%）", 11.5, 400, "#475569", "start")

# lanes
for _key, (x, title, sub, fill, accent, *_rest) in LANES.items():
    add(f'<rect x="{x}" y="{PANEL_TOP}" width="{LANE_W}" height="{PANEL_BOTTOM - PANEL_TOP}" rx="12" fill="{fill}"/>')
    text(x + 16, PANEL_TOP + 28, title, 15, 700, accent, "start", mono=True)
    text(x + LANE_W - 16, PANEL_TOP + 28, sub, 12, 500, accent, "end")

# ------------------------------------------------------------------ nodes
node("data", 1, "原始数据", ["3000 张地库照片 + 原始标注", "bash data/download.sh ← Hub"], mono_title=False)
node("data", 2, "prepare_sft.py", ["原始标注 → ShareGPT", "train_sft.json · test.json"])
node("data", 4, "augment_*.py", ["crop / 透视增强（不进 SFT 训练）", "让模型面对没见过的图片"])
node("data", 5, f"corrections/ · {N_CORR['train'] + N_CORR['test']} 条", [f"训练 {N_CORR['train']} 条 + 测试 {N_CORR['test']} 条", "apply_corrections.py → *_correct"], manual=True)

node("sft", 2, "lm", ["只训语言模型（ViT 冻结）"], badge=f"{ACC['lm']:.1f}")
node("sft", 3, "enable_vit", [f"解冻视觉编码器：+{ACC['enable_vit'] - ACC['lm']:.0f} pp"], badge=f"{ACC['enable_vit']:.1f}")
node("sft", 4, "mine_badcases.sh", ["预测训练集 + 增强数据", f"导出 {N_BAD} 个 bad case 待复核"])
node("sft", 6, "enable_vit_correct", ["用修正后的标签重训", "DPO / KTO 的基座模型"], badge=f"{ACC['enable_vit_correct']:.1f}")

node("dpo", 6, "mine_hardcases.sh", ["预测修正后训练集 + 增强", "找出模型仍会答错的样本"])
node("dpo", 7, "build_dpo_data.py", [f"训练 {N_HARD} 难 + {N_EASY} 简单", f"发布原图上的 {N_RELEASED} 对"])
node("dpo", 8, "dpo / kto", ["pref_ftx 0.2 · β 0.1 · 1 epoch", f"无中生有 {HALL_BASE} → {HALL_DPO}"], badge=f"{ACC['dpo']:.1f}")

node("eval", 7, "baseline_commercial.py", [f"Qwen {QWEN:.1f} · Doubao {DOUBAO:.1f}", f"Gemini {GEMINI:.1f}（零样本）"])
node("eval", 8, "compare_stages.py", ["两套测试标签统一打分", "→ eval/results/summary.md"])

# ------------------------------------------------------------------ result card (eval lane, rows 1-5)
cx0, cy0, cw, ch = LANES["eval"][0] + 15, ROW[1] - NH / 2, NW, ROW[5] + NH / 2 - (ROW[1] - NH / 2)
add(f'<rect x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" rx="10" fill="#FFFFFF" stroke="#FDBA74" stroke-width="1.5" filter="url(#shadow)"/>')
text(cx0 + 14, cy0 + 24, "结果 · 最大框准确率", 14, 600, "#0F172A", "start")
text(cx0 + 14, cy0 + 42, "test_correct · 500 张图", 11.5, 400, "#64748B", "start")
bars = [("lm", ACC["lm"], "#6EE7B7"), ("enable_vit", ACC["enable_vit"], "#34D399"),
        ("enable_vit_correct", ACC["enable_vit_correct"], "#34D399"),
        ("dpo", ACC["dpo"], "#A78BFA"), ("kto", ACC["kto"], "#C4B5FD"),
        ("Gemini-3-Flash", GEMINI, "#CBD5E1"), ("Qwen3-VL-Plus", QWEN, "#CBD5E1"), ("Doubao-Seed-2.0", DOUBAO, "#CBD5E1")]
lo, hi, bx, bmax = 60.0, 92.0, cx0 + 14, cw - 62
for i, (name, v, color) in enumerate(bars):
    y = cy0 + 70 + i * 41
    if i == 5:
        add(f'<line x1="{cx0 + 14}" y1="{y - 19}" x2="{cx0 + cw - 14}" y2="{y - 19}" stroke="#E2E8F0" stroke-dasharray="3 3"/>')
    text(bx, y, name, 11.5, 500, "#334155", "start", mono=True)
    bw = (v - lo) / (hi - lo) * bmax
    add(f'<rect x="{bx}" y="{y + 6}" width="{bmax}" height="9" rx="4.5" fill="#F1F5F9"/>')
    add(f'<rect x="{bx}" y="{y + 6}" width="{bw:.1f}" height="9" rx="4.5" fill="{color}"/>')
    text(bx + bmax + 8, y + 14.5, f"{v:.1f}", 12, 700, "#0F172A", "start")
text(cx0 + cw / 2, cy0 + ch - 30, "横轴从 60% 起", 11, 400, "#64748B")
text(cx0 + cw / 2, cy0 + ch - 13, "阶段 2–4 之间逐图对比均不显著", 11, 400, "#64748B")

# ------------------------------------------------------------------ DPO rationale card (dpo lane, rows 2-5)
dx0, dy0 = LANES["dpo"][0] + 15, ROW[2] - NH / 2
dh = 318
add(f'<rect x="{dx0}" y="{dy0}" width="{NW}" height="{dh}" rx="10" fill="#FFFFFF" stroke="#C4B5FD" stroke-width="1.5" stroke-dasharray="2 3"/>')
text(dx0 + 14, dy0 + 26, "为什么还要 DPO / KTO", 14, 600, "#0F172A", "start")
for i, line in enumerate(["阶段 3 剩下的错误多是难样本，", "对它们答错编号比不答更糟。", "目标：拿不准时宁可不答。"]):
    text(dx0 + 14, dy0 + 52 + i * 19, line, 12, 600 if i == 2 else 400, "#6D28D9" if i == 2 else "#475569", "start")
ty0 = dy0 + 132
text(dx0 + 14, ty0, "测试集变化", 11.5, 600, "#334155", "start")
text(dx0 + NW - 14, ty0, "基座 → DPO", 11.5, 600, "#334155", "end")
rows_ = [("无中生有（多报）", f"{HALL_BASE} → {HALL_DPO}"), ("漏检（不报）", f"{MISS_BASE} → {MISS_DPO}"),
         ("逐图 改对 / 改错", f"{len(PAIR['fixed'])} / {len(PAIR['broken'])}"),
         ("最大框准确率", f"{ACC['enable_vit_correct']:.1f} → {ACC['dpo']:.1f}")]
for i, (k, v) in enumerate(rows_):
    y = ty0 + 26 + i * 25
    add(f'<line x1="{dx0 + 14}" y1="{y - 17}" x2="{dx0 + NW - 14}" y2="{y - 17}" stroke="#EDE9FE"/>')
    text(dx0 + 14, y, k, 12, 400, "#475569", "start")
    text(dx0 + NW - 14, y, v, 12.5, 700, "#6D28D9", "end", mono=True)
text(dx0 + 14, ty0 + 136, f"McNemar p = {PAIR['p']:.2f}，不显著", 11, 400, "#64748B", "start")
text(dx0 + 14, ty0 + 160, f"⚠ {N_DROPPED} 对训练数据倾向少报车位：", 11.5, 600, "#B45309", "start")
text(dx0 + 14, ty0 + 178, "漏检增加不一定是“学会不答”", 11.5, 400, "#B45309", "start")

# ------------------------------------------------------------------ arrows
def r(lane):  # right edge of a node
    return cx(lane) + NW / 2


def left(lane):  # left edge of a node
    return cx(lane) - NW / 2


def top(row):
    return ROW[row] - NH / 2


def bot(row):
    return ROW[row] + NH / 2


gap = 2

arrow(f"M{cx('data')},{bot(1)} V{top(2) - gap}")
arrow(f"M{r('data')},{ROW[2]} H{left('sft') - gap}")
arrow(f"M{cx('sft')},{bot(2)} V{top(3) - gap}")
arrow(f"M{cx('sft')},{bot(3)} V{top(4) - gap}", "预测", cx("sft") + 30, (bot(3) + top(4)) / 2 + 5)
arrow(f"M{r('data')},{ROW[4]} H{left('sft') - gap}")
# bad cases -> manual review -> corrections
arrow(f"M{cx('sft')},{bot(4)} V{ROW[5] - 10} Q{cx('sft')},{ROW[5]} {cx('sft') - 10},{ROW[5]} H{r('data') + gap}",
      "人工复核", (r("data") + cx("sft")) / 2 + 4, ROW[5] - 6, color="#D97706", lcolor="#B45309")
# corrections -> stage 3
arrow(f"M{cx('data')},{bot(5)} V{ROW[6] - 10} Q{cx('data')},{ROW[6]} {cx('data') + 10},{ROW[6]} H{left('sft') - gap}",
      "train_sft_correct", (cx("data") + left("sft")) / 2 + 16, ROW[6] - 6)
arrow(f"M{r('sft')},{ROW[6]} H{left('dpo') - gap}")
arrow(f"M{cx('dpo')},{bot(6)} V{top(7) - gap}")
arrow(f"M{cx('dpo')},{bot(7)} V{top(8) - gap}")
# stage 3 is the base model of DPO/KTO
arrow(f"M{cx('sft')},{bot(6)} V{ROW[8] - 10} Q{cx('sft')},{ROW[8]} {cx('sft') + 10},{ROW[8]} H{left('dpo') - gap}",
      "合并后作为基座", (cx("sft") + left("dpo")) / 2 + 12, ROW[8] - 6, dashed=True)
arrow(f"M{r('dpo')},{ROW[8]} H{left('eval') - gap}")
arrow(f"M{cx('eval')},{bot(7)} V{top(8) - gap}")

# ------------------------------------------------------------------ shared library band
by = 900
add(f'<rect x="20" y="{by}" width="{W - 40}" height="88" rx="12" fill="#F8FAFC" stroke="#CBD5E1"/>')
text(38, by + 30, "src/park_slot_seer · pss", 15, 700, "#0F172A", "start", mono=True)
text(38, by + 52, "所有阶段共用的命令", 12, 400, "#64748B", "start")
text(38, by + 70, "评测 · 挖掘 · 分析都通过它完成", 12, 400, "#64748B", "start")
chips = [("pss serve", "vLLM 部署模型"), ("pss predict", "预测 + 打分"), ("pss evaluate", "离线复算指标"),
         ("pss analyze", "错误分析 / bad case"), ("pss visualize", "画框")]
x = 262
for name, desc in chips:
    add(f'<rect x="{x}" y="{by + 18}" width="150" height="52" rx="8" fill="#FFFFFF" stroke="#CBD5E1"/>')
    text(x + 75, by + 40, name, 13, 600, "#0F172A", mono=True)
    text(x + 75, by + 59, desc, 11.5, 400, "#64748B")
    x += 160
add("</svg>")
open(OUT, "w", encoding="utf-8").write("\n".join(out))
print("wrote", OUT)
