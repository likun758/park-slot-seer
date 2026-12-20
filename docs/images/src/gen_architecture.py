"""Generate docs/images/architecture.svg (light theme). Usage: python docs/images/src/gen_architecture.py docs/images/architecture.svg"""
import sys
from xml.sax.saxutils import escape as esc

OUT = sys.argv[1]
W, H = 1080, 790
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Hiragino Sans GB','Microsoft YaHei','Noto Sans CJK SC',sans-serif"
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,'PingFang SC','Microsoft YaHei',monospace"
out = []
add = out.append


def text(x, y, s, size=12, weight=400, fill="#334155", anchor="start", mono=False):
    add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
        f'text-anchor="{anchor}" font-family="{MONO if mono else FONT}">{esc(s)}</text>')


def box(x, y, w, h, fill="#FFFFFF", stroke="#CBD5E1", dash=False, shadow=True, rx=10):
    d = ' stroke-dasharray="5 3"' if dash else ""
    f = ' filter="url(#shadow)"' if shadow else ""
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"{d}{f}/>')


def arrow(d, color="#64748B", dashed=False):
    da = ' stroke-dasharray="5 4"' if dashed else ""
    add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.6"{da} marker-end="url(#arrow)"/>')


def label(x, y, s, color="#475569", mono=True):
    w = sum(12 if ord(c) > 255 else 7.2 for c in s) + 10
    add(f'<rect x="{x - w / 2:.1f}" y="{y - 13}" width="{w:.1f}" height="18" rx="4" fill="#FFFFFF"/>')
    text(x, y, s, 11.5, 600, color, "middle", mono)


add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
add("""<defs>
  <filter id="shadow" x="-5%" y="-5%" width="110%" height="125%"><feDropShadow dx="0" dy="1" stdDeviation="1.2" flood-color="#0F172A" flood-opacity="0.08"/></filter>
  <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#64748B"/></marker>
</defs>""")
add(f'<rect width="{W}" height="{H}" rx="14" fill="#FFFFFF" stroke="#E2E8F0"/>')
text(28, 42, "项目架构：阶段目录 → 执行引擎 → 存储", 20, 700, "#0F172A")
text(28, 66, "上层是 git 中的代码和配置，中层是它们调用的工具，下层是不进 git 的数据和模型", 12.5, 400, "#64748B")

X0, CW, GAP = 152, 212, 16          # content columns


def col(i):
    return X0 + i * (CW + GAP)


LBL_X = 20


def band(y, h, title, sub, fill):
    add(f'<rect x="20" y="{y}" width="{W - 40}" height="{h}" rx="12" fill="{fill}"/>')
    text(LBL_X + 16, y + 30, title, 14, 700, "#0F172A")
    for i, s in enumerate(sub):
        text(LBL_X + 16, y + 50 + i * 17, s, 11.5, 400, "#64748B")


# ---------------------------------------------------------------- layer 1: stage directories
L1, L1H = 88, 196
band(L1, L1H, "阶段目录", ["git 跟踪", "每个目录一个", "README"], "#F8FAFC")
stages = [
    ("data/", "#1D4ED8", "#93C5FD", "#EFF6FF",
     ["download.sh", "prepare_sft.py", "apply_corrections.py", "corrections/  44 条", "augment_crop.py", "augment_perspective.py"]),
    ("sft/", "#047857", "#6EE7B7", "#ECFDF5",
     ["configs/  3 个阶段", "train.sh · export.sh", "evaluate.sh", "mine_badcases.sh", "", "results/  参考结果"]),
    ("dpo/", "#6D28D9", "#C4B5FD", "#F5F3FF",
     ["configs/  dpo · kto", "train.sh · export.sh", "evaluate.sh", "mine_hardcases.sh", "build_dpo_data.py", "results/  参考结果"]),
    ("eval/", "#C2410C", "#FDBA74", "#FFF7ED",
     ["compare_stages.py", "baseline_commercial.py", "make_figures.py", "", "", "results/summary.md"]),
]
for i, (name, accent, stroke, fill, items) in enumerate(stages):
    x, y = col(i), L1 + 14
    box(x, y, CW, L1H - 28, fill, stroke)
    text(x + 14, y + 25, name, 15, 700, accent, mono=True)
    for j, it in enumerate(items):
        text(x + 14, y + 50 + j * 21, it, 11.5, 400, "#334155", mono=True)

# ---------------------------------------------------------------- layer 2: engines
L2, L2H = L1 + L1H + 26, 196
band(L2, L2H, "执行引擎", ["脚本调用的", "工具和库"], "#F8FAFC")
ra, rh = L2 + 14, 62
box(col(0), ra, CW, rh)
text(col(0) + 14, ra + 25, "Python 脚本", 13.5, 600, "#0F172A")
text(col(0) + 14, ra + 45, "albumentations 数据增强", 12, 400, "#475569")
box(col(1), ra, 2 * CW + GAP, rh)
text(col(1) + 14, ra + 25, "LLaMA-Factory 0.9.4", 13.5, 600, "#0F172A", mono=True)
text(col(1) + 14, ra + 45, "llamafactory-cli train → LoRA；llamafactory-cli export → 合并", 12, 400, "#475569")
box(col(3), ra, CW, rh)
text(col(3) + 14, ra + 25, "商业模型 API", 13.5, 600, "#0F172A")
text(col(3) + 14, ra + 45, "OpenAI 兼容接口，密钥在 .env", 12, 400, "#475569")

rb = ra + rh + 14
rbh = 92
box(col(0), rb, CW, rbh, "#FFFFFF", "#CBD5E1", dash=True, shadow=False)
text(col(0) + 14, rb + 25, "tests/ · CI", 13.5, 600, "#0F172A", mono=True)
text(col(0) + 14, rb + 45, "指标与数据可复现性检查", 12, 400, "#475569")
pw = 3 * CW + 2 * GAP
box(col(1), rb, pw, rbh, "#FFFFFF", "#94A3B8")
text(col(1) + 14, rb + 24, "src/park_slot_seer · pss", 13.5, 700, "#0F172A", mono=True)
text(col(1) + pw - 14, rb + 24, "sft / dpo / eval 共用的命令", 11.5, 400, "#64748B", "end")
chips = [("serve", "vLLM 0.11 :8000"), ("predict", "预测 + 打分"), ("evaluate", "复算指标"), ("analyze", "错误 / bad case"), ("visualize", "画框")]
cwid = (pw - 28 - 4 * 8) / 5
cx = col(1) + 14
for name, desc in chips:
    add(f'<rect x="{cx:.1f}" y="{rb + 36}" width="{cwid:.1f}" height="44" rx="7" fill="#F8FAFC" stroke="#E2E8F0"/>')
    text(cx + cwid / 2, rb + 54, "pss " + name, 12, 600, "#0F172A", "middle", mono=True)
    text(cx + cwid / 2, rb + 71, desc, 11, 400, "#64748B", "middle")
    cx += cwid + 8

# ---------------------------------------------------------------- layer 3: storage (lifecycle order)
L3, L3H = L2 + L2H + 26, 222
band(L3, L3H, "存储", ["不进 git", "目录里只有", "README 和", ".gitkeep"], "#F8FAFC")
SW, SG = 136, 54                     # storage box width / gap with arrow


def sx(i):
    return X0 + i * (SW + SG)


sy, sh = L3 + 20, 136


def store(i, title, lines, y=sy, h=sh, accent="#0F172A", fill="#FFFFFF", stroke="#94A3B8", dash=False):
    x = sx(i)
    box(x, y, SW, h, fill, stroke, dash=dash)
    add(f'<rect x="{x}" y="{y}" width="{SW}" height="5" rx="2.5" fill="{stroke}"/>')
    text(x + 12, y + 26, title, 13, 700, accent, mono=True)
    for j, s in enumerate(lines):
        text(x + 12, y + 47 + j * 18, s, 11.5, 400, "#475569")


store(0, "Hub（私有）", ["ModelScope /", "Hugging Face", "数据集 · LoRA", "最终模型"], stroke="#F59E0B", fill="#FFFBEB")
half = (sh - 10) / 2
store(1, "pretrained/", ["基座模型 · 4 GB"], y=sy, h=half)
store(1, "data/parking/", ["数据集 · 2.2 GB"], y=sy + half + 10, h=half)
store(2, "saves/", ["<阶段>/ LoRA", "70–100 MB / 个", "", "← train.sh"])
store(3, "saves/merged/", ["<阶段>/ 完整模型", "约 4 GB / 个", "", "← export.sh"])
store(4, "outputs/", ["<阶段>/ 预测、", "指标、错误分析", "", "← evaluate.sh"])

mid = sy + sh / 2
for yy in (sy + half / 2, sy + half + 10 + half / 2):
    arrow(f"M{sx(0) + SW},{yy} H{sx(1) - 2}")
label((sx(0) + SW + sx(1)) / 2, mid + 5, "下载", mono=False)
for i, name in [(1, "训练"), (2, "合并"), (3, "预测")]:
    arrow(f"M{sx(i) + SW},{mid} H{sx(i + 1) - 2}")
    label((sx(i) + SW + sx(i + 1)) / 2, mid - 10, name, mono=False)

# shortcut: download released weights instead of training
by = sy + sh + 32
c0, c2, c3 = sx(0) + SW / 2, sx(2) + SW / 2, sx(3) + SW / 2
arrow(f"M{c0},{sy + sh} V{by - 10} Q{c0},{by} {c0 + 10},{by} H{c3 - 10} Q{c3},{by} {c3},{by - 10} V{sy + sh + 2}", "#D97706", dashed=True)
arrow(f"M{c2},{by} V{sy + sh + 2}", "#D97706", dashed=True)
text((c0 + c2) / 2, by + 20, "不想训练：直接下载已发布的 LoRA 或最终模型", 11.5, 600, "#B45309", "middle")

# ---------------------------------------------------------------- vertical "uses" hints between layers
for i in range(4):
    x = col(i) + CW / 2
    arrow(f"M{x},{L1 + L1H - 14} V{L2 + 12}")
add("</svg>")
open(OUT, "w", encoding="utf-8").write("\n".join(out))
print("wrote", OUT)
