from src.text_cleaning import clean_wiki_text, extract_categories, normalize_spaces


def test_normalize_spaces() -> None:
    assert normalize_spaces("  Привет   мир \n\n\n тест ") == "Привет мир\n\nтест"


def test_clean_wiki_text_simple_text_not_empty() -> None:
    text = clean_wiki_text("'''Москва''' открыла [[метро|новую станцию]]. <ref>Источник</ref>")
    assert text
    assert "новую станцию" in text


def test_extract_categories() -> None:
    raw = "[[Категория:Россия]]\n[[Category:Transport|*]]"
    assert set(extract_categories(raw)) == {"Россия", "Transport"}
