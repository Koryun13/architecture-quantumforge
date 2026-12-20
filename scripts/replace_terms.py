"""Task 2, step 3: replace the universe's key terms with invented ones.

  python scripts/replace_terms.py          # data/raw/*.md -> knowledge_base/*.md

Logic:
  * terms_map.json dictionary (original -> invented);
  * all terms go into one regex sorted by length, so compound names ("Darth Vader",
    "Galactic Empire") are replaced before their parts ("Vader", "Empire") and names stay consistent;
  * word boundaries and case sensitivity: "Force" is replaced, "forces" is not;
  * plural (-s) and possessive ('s) forms are handled automatically;
  * lowercase terms (lightsaber, droid) also get a capitalized variant;
  * the a/an article is fixed in front of a replaced word;
  * the file name is built from the replaced article title.
Afterwards the script checks that no original term is left in the texts.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "knowledge_base"
# Words that would reveal the universe even if missing from the dictionary
CANARIES = ["Lucas", "Lucasfilm", "Disney", "Wookieepedia", "Skywalker", "Jedi", "Sith",
            "Vader", "Tatooine", "lightsaber", "Death Star", "Star Wars"]


def load_map() -> dict[str, str]:
    raw = json.loads((ROOT / "terms_map.json").read_text(encoding="utf-8"))
    full = dict(raw)
    for src, dst in raw.items():
        if src[0].islower():  # lightsaber -> Lightsaber
            full.setdefault(src[0].upper() + src[1:], dst[0].upper() + dst[1:])
    return full


def build_replacer(terms: dict[str, str]):
    keys = sorted(terms, key=len, reverse=True)
    pattern = re.compile(r"(?<![\w-])(" + "|".join(re.escape(k) for k in keys) + r")(s|es)?(?![\w])")

    def repl(m: re.Match) -> str:
        return terms[m.group(1)] + (m.group(2) or "")

    # fix the article after replacement: "a Jedi" -> "a Aethari" -> "an Aethari" (new words only)
    vowel_words = sorted({v.split()[0] for v in terms.values() if v[0] in "AEIOUaeiou"}, key=len, reverse=True)
    article = re.compile(r"\b([Aa]) (?=(" + "|".join(map(re.escape, vowel_words)) + r")\b)")

    def apply(text: str) -> str:
        return article.sub(r"\1n ", pattern.sub(repl, text))

    return apply


def slugify(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    terms = load_map()
    replace = build_replacer(terms)
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.md"):
        old.unlink()

    leaks: dict[str, int] = {}
    for path in sorted(RAW.glob("*.md")):
        text = replace(path.read_text(encoding="utf-8"))
        title = text.splitlines()[0].lstrip("# ").strip()
        (OUT / f"{slugify(title)}.md").write_text(text, encoding="utf-8")
        for word in set(terms) | set(CANARIES):
            n = len(re.findall(rf"(?<![\w-]){re.escape(word)}(?!\w)", text))
            if n:
                leaks[word] = leaks.get(word, 0) + n
        print(f"{path.name:45s} -> {slugify(title)}.md")

    print(f"\nDocuments: {len(list(OUT.glob('*.md')))}, dictionary terms: {len(terms)}")
    if leaks:
        print("Original terms left:", leaks)
        return 1
    print("Check passed: no original terms left in the knowledge base.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
