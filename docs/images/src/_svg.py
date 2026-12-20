"""Tiny helpers shared by the diagram generators (light theme, no dependencies)."""

from __future__ import annotations

from xml.sax.saxutils import escape

FONT = ("-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Hiragino Sans GB',"
        "'Microsoft YaHei','Noto Sans CJK SC',sans-serif")
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,'PingFang SC','Microsoft YaHei',monospace"

INK, BODY, MUTED, LINE, PANEL = "#0F172A", "#334155", "#64748B", "#CBD5E1", "#F8FAFC"
BLUE = ("#1D4ED8", "#93C5FD", "#EFF6FF")      # accent, stroke, fill
GREEN = ("#047857", "#6EE7B7", "#ECFDF5")
PURPLE = ("#6D28D9", "#C4B5FD", "#F5F3FF")
ORANGE = ("#C2410C", "#FDBA74", "#FFF7ED")
RED = ("#B91C1C", "#FCA5A5", "#FEF2F2")
AMBER = ("#B45309", "#F59E0B", "#FFFBEB")
SLATE = (BODY, LINE, PANEL)


def text_width(s: str, size: float, mono: bool = False) -> float:
    """Rough rendered width, good enough to size label backgrounds."""
    return sum(size * (1.0 if ord(c) > 0x2E7F else (0.6 if mono else 0.56)) for c in s)


class Svg:
    def __init__(self, width: int, height: int, title: str, subtitle: str = ""):
        self.w, self.h = width, height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            "<defs>",
            '<filter id="shadow" x="-5%" y="-5%" width="110%" height="125%"><feDropShadow dx="0" dy="1" '
            'stdDeviation="1.2" flood-color="#0F172A" flood-opacity="0.08"/></filter>',
        ]
        for name, color in [("arrow", MUTED), ("arrowRed", RED[0]), ("arrowGreen", GREEN[0]), ("arrowAmber", AMBER[1])]:
            self.parts.append(
                f'<marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker>')
        self.parts.append("</defs>")
        self.rect(0, 0, width, height, fill="#FFFFFF", stroke="#E2E8F0", rx=14)
        self.text(28, 42, title, 20, 700, INK)
        if subtitle:
            self.text(28, 66, subtitle, 12.5, 400, MUTED)

    def add(self, s: str) -> None:
        self.parts.append(s)

    def text(self, x, y, s, size=12, weight=400, fill=BODY, anchor="start", mono=False, italic=False):
        style = ' font-style="italic"' if italic else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
                 f'text-anchor="{anchor}" font-family="{MONO if mono else FONT}"{style}>{escape(str(s))}</text>')

    def rect(self, x, y, w, h, fill="#FFFFFF", stroke=LINE, rx=10, dash=False, shadow=False, width=1.5, opacity=None):
        extra = (' stroke-dasharray="5 3"' if dash else "") + (' filter="url(#shadow)"' if shadow else "")
        extra += f' fill-opacity="{opacity}"' if opacity is not None else ""
        stroke_attr = f'stroke="{stroke}" stroke-width="{width}"' if stroke else 'stroke="none"'
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
                 f'{stroke_attr}{extra}/>')

    def card(self, x, y, w, h, palette=SLATE, dash=False, fill=None):
        self.rect(x, y, w, h, fill or "#FFFFFF", palette[1], dash=dash, shadow=not dash)

    def line(self, x1, y1, x2, y2, color=LINE, width=1, dash=False):
        d = ' stroke-dasharray="3 3"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"{d}/>')

    def arrow(self, d, color=MUTED, dashed=False, marker="arrow", width=1.6):
        da = ' stroke-dasharray="5 4"' if dashed else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{da} marker-end="url(#{marker})"/>')

    def label(self, x, y, s, size=11.5, color=BODY, weight=600, bg="#FFFFFF", mono=False):
        w = text_width(s, size, mono) + 10
        self.rect(x - w / 2, y - size - 1, w, size + 7, fill=bg, stroke=None, rx=4)
        self.text(x, y, s, size, weight, color, "middle", mono)

    def pill(self, x, y, s, palette, size=12):
        w = text_width(s, size) + 16
        self.rect(x, y - size - 3, w, size + 9, fill=palette[2], stroke=palette[1], rx=(size + 9) / 2, width=1)
        self.text(x + w / 2, y + 1, s, size, 700, palette[0], "middle")
        return w

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.parts + ["</svg>"]) + "\n")
