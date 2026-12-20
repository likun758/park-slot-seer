"""``pss``: the commands shared by every stage.

    pss serve     <model>                      start vLLM (OpenAI-compatible API on :8000)
    pss predict   --data ... --output ...      run the served model on a label file and score it
    pss evaluate  <predictions> [--gt ...]     re-score saved predictions (no GPU)
    pss analyze   {badcases,errors} ...        bad cases for review / error-type breakdown
    pss visualize <predictions> ...            draw boxes on images

Run ``pss <command> --help`` for the options of each command.
"""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "serve": "serve",
    "predict": "predict",
    "evaluate": "evaluate",
    "analyze": "analysis",
    "visualize": "visualize",
}


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in {"-h", "--help"}:
        print(__doc__.strip())
        return
    if argv[0] in {"-V", "--version"}:
        from . import __version__

        print(__version__)
        return
    if argv[0] not in COMMANDS:
        raise SystemExit(f"unknown command {argv[0]!r}; choose from: {', '.join(COMMANDS)}")
    importlib.import_module(f"park_slot_seer.{COMMANDS[argv[0]]}").main(argv[1:])


if __name__ == "__main__":
    main()
