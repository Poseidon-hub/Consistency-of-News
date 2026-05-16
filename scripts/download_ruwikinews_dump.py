from __future__ import annotations

import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import config


def _progress(block_num: int, block_size: int, total_size: int) -> None:
    if total_size <= 0:
        return
    downloaded = block_num * block_size
    percent = min(100.0, downloaded * 100.0 / total_size)
    print(f"\rDownloading: {percent:5.1f}%", end="")


def main() -> int:
    config.ensure_project_dirs()
    target = config.DEFAULT_DUMP_PATH
    if target.exists():
        print(f"Dump already exists: {target}")
        return 0

    print(f"Downloading {config.DEFAULT_DUMP_URL}")
    try:
        urllib.request.urlretrieve(config.DEFAULT_DUMP_URL, target, _progress)
    except (urllib.error.URLError, OSError) as exc:
        print(f"\nFailed to download dump: {exc}", file=sys.stderr)
        return 1
    print(f"\nSaved: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
