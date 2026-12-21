"""Task 2: the knowledge base is anonymized and large enough."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KB = sorted((ROOT / "knowledge_base").glob("*.md"))


def test_at_least_30_documents():
    assert len(KB) >= 30


CANARIES = ["Jedi", "Sith", "Skywalker", "Vader", "Tatooine", "lightsaber", "hyperdrive",
            "droid", "Wookiee", "Star Wars", "Lucasfilm", "Order 66"]


def find_term(term: str, text: str) -> bool:
    # a hyphen is not a boundary guard: "anti-Jedi" and "Pre-hyperdrive" must be caught too
    return re.search(rf"(?<![^\W_]){re.escape(term)}(?![^\W_])", text, re.IGNORECASE) is not None


def test_no_original_terms_left():
    terms = json.loads((ROOT / "terms_map.json").read_text(encoding="utf-8"))
    leaks = {}
    for path in KB:
        text = path.read_text(encoding="utf-8")
        for src in set(terms) | set(CANARIES):
            if re.search(rf"(?<![^\W_]){re.escape(src)}(?![^\W_])", text):
                leaks.setdefault(src, []).append(path.name)
    assert not leaks


def test_no_canaries_in_hyphenated_compounds():
    leaks = [(path.name, word) for path in KB for word in CANARIES
             if find_term(word, path.read_text(encoding="utf-8"))]
    assert not leaks
