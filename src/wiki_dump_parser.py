from __future__ import annotations

import bz2
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from src import config
from src.text_cleaning import clean_wiki_text, extract_categories, extract_intro


SERVICE_PREFIXES = (
    "категория:",
    "category:",
    "шаблон:",
    "template:",
    "файл:",
    "file:",
    "изображение:",
    "image:",
    "обсуждение:",
    "user:",
    "участник:",
    "wikinews:",
    "викиновости:",
    "портал:",
    "module:",
    "модуль:",
    "mediawiki:",
    "справка:",
)


def _strip_namespace(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _find_direct_child_text(element: ET.Element, child_name: str) -> str:
    for child in element:
        if _strip_namespace(child.tag) == child_name:
            return child.text or ""
    return ""


def _find_revision_text(page: ET.Element) -> str:
    for child in page.iter():
        if _strip_namespace(child.tag) == "text":
            return child.text or ""
    return ""


def _find_revision_timestamp(page: ET.Element) -> str:
    for child in page.iter():
        if _strip_namespace(child.tag) == "timestamp":
            return child.text or ""
    return ""


def _has_redirect(page: ET.Element, raw_wikitext: str) -> bool:
    if any(_strip_namespace(child.tag) == "redirect" for child in page):
        return True
    return bool(re.match(r"^\s*#(?:REDIRECT|ПЕРЕНАПРАВЛЕНИЕ)", raw_wikitext or "", re.IGNORECASE))


def _is_service_title(title: str) -> bool:
    lowered = title.strip().lower()
    return lowered.startswith(SERVICE_PREFIXES)


def _extract_date(raw_wikitext: str, timestamp: str) -> str:
    for pattern in [
        r"\|\s*дата\s*=\s*([^\n|}]+)",
        r"\|\s*date\s*=\s*([^\n|}]+)",
        r"\{\{\s*Дата\s*\|\s*([^}]+)\}\}",
    ]:
        match = re.search(pattern, raw_wikitext or "", flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return timestamp[:10] if timestamp else ""


def parse_ruwikinews_dump(
    dump_path: Path,
    max_articles: Optional[int] = None,
    min_text_chars: int = 300,
) -> list[dict]:
    articles: list[dict] = []
    dump_path = Path(dump_path)
    skipped = 0
    scanned_pages = 0

    if not dump_path.exists():
        raise FileNotFoundError(f"Дамп Викиновостей не найден: {dump_path}")

    print("Parsing Wikinews dump...")
    print(f"Dump path: {dump_path}")
    if max_articles is None:
        print("Target valid articles: FULL DUMP")
    else:
        print(f"Target valid articles: {max_articles}")

    with bz2.open(dump_path, "rb") as f:
        context = ET.iterparse(f, events=("end",))
        for _, elem in context:
            if _strip_namespace(elem.tag) != "page":
                continue

            scanned_pages += 1
            title = _find_direct_child_text(elem, "title").strip()
            ns = _find_direct_child_text(elem, "ns").strip()
            article_id = _find_direct_child_text(elem, "id").strip()
            raw_wikitext = _find_revision_text(elem)

            if ns != "0" or not title or _has_redirect(elem, raw_wikitext) or _is_service_title(title):
                skipped += 1
                elem.clear()
                continue

            clean_text = clean_wiki_text(raw_wikitext)[: config.MAX_TEXT_CHARS]
            if len(clean_text) < min_text_chars:
                skipped += 1
                elem.clear()
                continue

            timestamp = _find_revision_timestamp(elem)
            categories = extract_categories(raw_wikitext)
            source_url = "https://ru.wikinews.org/wiki/" + quote(title.replace(" ", "_"))
            intro_text = extract_intro(clean_text)

            articles.append(
                {
                    "article_id": article_id,
                    "title": title,
                    "raw_wikitext": raw_wikitext,
                    "clean_text": clean_text,
                    "intro_text": intro_text,
                    "categories": categories,
                    "date": _extract_date(raw_wikitext, timestamp),
                    "source_url": source_url,
                }
            )

            if max_articles is None:
                if len(articles) % 500 == 0:
                    print(f"Saved articles: {len(articles)}")
            else:
                if len(articles) % 500 == 0 or len(articles) >= max_articles:
                    print(f"Saved articles: {len(articles)} / {max_articles}")

            elem.clear()
            if max_articles is not None and len(articles) >= max_articles:
                print("Reached target articles. Stopping parser.")
                break

    print(f"Parsed articles: {len(articles)}")
    print(f"Skipped short/service pages: {skipped}")
    print(f"Saved articles: {len(articles)}")
    return articles
