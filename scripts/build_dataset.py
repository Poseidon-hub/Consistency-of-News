from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import config
from src.cli import build_dataset_from_source


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", type=Path, default=config.DEFAULT_DUMP_PATH)
    parser.add_argument("--max-articles", type=int, default=config.MAX_ARTICLES_DEFAULT)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    build_dataset_from_source(sample=args.sample, dump_path=args.dump, max_articles=args.max_articles)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
