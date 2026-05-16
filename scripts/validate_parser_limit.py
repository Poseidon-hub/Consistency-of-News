from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import config
from src.wiki_dump_parser import parse_ruwikinews_dump


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Wikinews parser max_articles limit")
    parser.add_argument("--dump", type=Path, default=config.DEFAULT_DUMP_PATH)
    parser.add_argument("--max-articles", type=int, default=100)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if not args.dump.exists():
        print(f"SKIPPED: Дамп Викиновостей не найден: {args.dump}")
        return 0

    articles = parse_ruwikinews_dump(
        args.dump,
        max_articles=args.max_articles,
        min_text_chars=config.MIN_TEXT_CHARS,
    )
    saved_articles = len(articles)
    print(f"saved_articles={saved_articles}")
    if saved_articles > args.max_articles:
        print(
            f"Parser limit failed: saved {saved_articles} articles with max_articles={args.max_articles}",
            file=sys.stderr,
        )
        return 1

    print("PARSER LIMIT VALIDATION PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
