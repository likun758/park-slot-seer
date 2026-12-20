"""The committed diagrams must match what their generators produce from the published results."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs/images/src"


def run(*args: str) -> None:
    subprocess.run([sys.executable, *args], check=True, cwd=ROOT, capture_output=True)


def test_single_figures_are_current(tmp_path):
    for name in ("pipeline", "architecture"):
        out = tmp_path / f"{name}.svg"
        run(str(SRC / f"gen_{name}.py"), str(out))
        assert out.read_text(encoding="utf-8") == (ROOT / f"docs/images/{name}.svg").read_text(encoding="utf-8"), (
            f"docs/images/{name}.svg is stale: run python docs/images/src/gen_{name}.py docs/images/{name}.svg")


def test_analysis_figures_are_current(tmp_path):
    run(str(SRC / "gen_analysis.py"), "--out", str(tmp_path))
    for svg in sorted(tmp_path.glob("*.svg")):
        assert svg.read_text(encoding="utf-8") == (ROOT / "docs/images" / svg.name).read_text(encoding="utf-8"), (
            f"docs/images/{svg.name} is stale: run python docs/images/src/gen_analysis.py")
