from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]


def main() -> int:
    return subprocess.run(
        [sys.executable, "main.py", "--ui-only"],
        cwd=ROOT_DIR,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
