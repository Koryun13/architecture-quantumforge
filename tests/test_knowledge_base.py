"""Task 2: the knowledge base is anonymized and large enough."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KB = sorted((ROOT / "knowledge_base").glob("*.md"))


def test_at_least_30_documents():
    assert len(KB) >= 30


def test_no_original_terms_left():
    terms = json.loads((ROOT / "terms_map.json").read_text(encoding="utf-8"))
    leaks = {}
    for path in KB:
        text = path.read_text(encoding="utf-8")
        for src in terms:
            if re.search(rf"(?<![\w-]){re.escape(src)}(?!\w)", text):
                leaks.setdefault(src, []).append(path.name)
    assert not leaks
