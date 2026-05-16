from __future__ import annotations

import html
import re

try:
    import mwparserfromhell
except ImportError:  # pragma: no cover - optional fallback
    mwparserfromhell = None


_CATEGORY_RE = re.compile(r"\[\[(?:Категория|Category):([^\]|#]+)(?:[^\]]*)\]\]", re.IGNORECASE)


def normalize_spaces(text: str) -> str:
    text = html.unescape(text or "")
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_categories(raw_text: str) -> list[str]:
    categories = []
    for match in _CATEGORY_RE.finditer(raw_text or ""):
        category = normalize_spaces(match.group(1))
        if category:
            categories.append(category)
    return sorted(set(categories))


def _fallback_clean(raw_text: str) -> str:
    text = raw_text or ""
    text = re.sub(r"<ref[^>/]*>.*?</ref>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<ref[^>]*/>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    text = re.sub(r"\{\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}\}", " ", text)
    text = re.sub(r"\{\|.*?\|\}", " ", text, flags=re.DOTALL)
    text = _CATEGORY_RE.sub(" ", text)
    text = re.sub(r"\[\[(?:Файл|File|Изображение|Image):[^\]]+\]\]", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\[\[([^|\]]+)\|([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[https?://[^\s\]]+\s*([^\]]*)\]", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"'{2,}", "", text)
    text = re.sub(r"={2,}\s*([^=]+)\s*={2,}", r"\n\1\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"^\s*[\*\#;:]+", " ", text, flags=re.MULTILINE)
    return normalize_spaces(text)


def clean_wiki_text(raw_text: str) -> str:
    if not raw_text:
        return ""

    text = raw_text
    text = re.sub(r"<ref[^>/]*>.*?</ref>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<ref[^>]*/>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    text = _CATEGORY_RE.sub(" ", text)
    text = re.sub(r"\[\[(?:Файл|File|Изображение|Image):[^\]]+\]\]", " ", text, flags=re.IGNORECASE)

    if mwparserfromhell is not None:
        try:
            wikicode = mwparserfromhell.parse(text)
            text = wikicode.strip_code(normalize=True, collapse=True)
        except Exception:
            text = _fallback_clean(text)
    else:
        text = _fallback_clean(text)

    text = re.sub(r"\{\|.*?\|\}", " ", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"^\s*[\*\#;:]+", " ", text, flags=re.MULTILINE)
    return normalize_spaces(text)


def extract_intro(clean_text: str, max_chars: int = 1000) -> str:
    text = normalize_spaces(clean_text)
    if len(text) <= max_chars:
        return text

    cut = text[:max_chars]
    sentence_end = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
    if sentence_end > max_chars * 0.5:
        return normalize_spaces(cut[: sentence_end + 1])
    return normalize_spaces(cut)
