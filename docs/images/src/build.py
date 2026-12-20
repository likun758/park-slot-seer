"""Regenerate every SVG in docs/images/ from the published results (no GPU, no dataset).

    uv run python docs/images/src/build.py

The example images and loss curves need the dataset or a training run: see gen_examples.py.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent


def main() -> None:
    for name in ("pipeline", "architecture"):
        subprocess.run([sys.executable, str(HERE / f"gen_{name}.py"), str(OUT / f"{name}.svg")], check=True)
    subprocess.run([sys.executable, str(HERE / "gen_analysis.py"), "--out", str(OUT)], check=True)


if __name__ == "__main__":
    main()
