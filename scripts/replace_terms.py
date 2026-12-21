"""Task 2, step 3: replace the universe's key terms with invented ones.

  python scripts/replace_terms.py             # data/raw/*.md -> knowledge_base/*.md
  python scripts/replace_terms.py --in-place  # re-apply the dictionary to knowledge_base/*.md

Logic:
  * terms_map.json dictionary (original -> invented);
  * all terms go into one regex sorted by length, so compound names ("Darth Vader",
    "Galactic Empire") are replaced before their parts ("Vader", "Empire") and names stay consistent;
  * word boundaries and case sensitivity: "Force" is replaced, "forces" is not;
  * parts of hyphenated compounds are replaced too: "anti-Jedi" -> "anti-Aethari",
    "Pre-hyperdrive" -> "Pre-slipdrive" (longer keys like "Obi-Wan" still win);
  * plural (-s) and possessive ('s) forms are handled automatically;
  * lowercase terms (lightsaber, droid) also get a capitalized variant;
  * the a/an article is fixed in front of a replaced word in both directions;
  * the file name is built from the replaced article title.
Afterwards the script checks that no original term is left in the texts.
"""
import argparse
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
# Only a preceding letter/digit blocks a match: a hyphen does not, so compounds are covered
BOUNDARY_LEFT = r"(?<![^\W_])"


def load_map() -> dict[str, str]:
    raw = json.loads((ROOT / "terms_map.json").read_text(encoding="utf-8"))
    full = dict(raw)
    for src, dst in raw.items():
        if src[0].islower():  # lightsaber -> Lightsaber
            full.setdefault(src[0].upper() + src[1:], dst[0].upper() + dst[1:])
    return full


def build_replacer(terms: dict[str, str]):
    keys = sorted(terms, key=len, reverse=True)
    pattern = re.compile(BOUNDARY_LEFT + "(" + "|".join(re.escape(k) for k in keys) + r")(s|es)?(?![^\W_])")

    def repl(m: re.Match) -> str:
        return terms[m.group(1)] + (m.group(2) or "")

    # fix the article after replacement (new words only):
    # "a Jedi" -> "a Aethari" -> "an Aethari", "an R2-series" -> "an K7-series" -> "a K7-series"
    def words_re(words: set[str]) -> str:
        return "|".join(map(re.escape, sorted(words, key=len, reverse=True)))

    first = {v.split()[0] for v in terms.values()}
    vowel = {w for w in first if w[0] in "AEIOUaeiou"}
    a_to_an = re.compile(r"\b([Aa]) (?=(?:" + words_re(vowel) + r")\b)")
    an_to_a = re.compile(r"\b([Aa])n (?=(?:" + words_re(first - vowel) + r")\b)")

    def apply(text: str) -> str:
        text = pattern.sub(repl, text)
        return an_to_a.sub(r"\1 ", a_to_an.sub(r"\1n ", text))

    return apply


def slugify(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")


def find_leaks(text: str, words: set[str]) -> dict[str, int]:
    found = {}
    for word in words:
        n = len(re.findall(BOUNDARY_LEFT + re.escape(word) + r"(?![^\W_])", text))
        if n:
            found[word] = n
    return found


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-place", action="store_true",
                        help="re-apply the dictionary to knowledge_base/ instead of data/raw/")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    terms = load_map()
    replace = build_replacer(terms)
    OUT.mkdir(exist_ok=True)
    sources = {p: p.read_bytes().decode("utf-8") for p in sorted((OUT if args.in_place else RAW).glob("*.md"))}
    if not sources:
        print(f"No source documents in {OUT if args.in_place else RAW}")
        return 1
    for old in OUT.glob("*.md"):
        old.unlink()

    leaks: dict[str, int] = {}
    for path, raw in sources.items():
        text = replace(raw)
        title = text.splitlines()[0].lstrip("# ").strip()
        (OUT / f"{slugify(title)}.md").write_bytes(text.encode("utf-8"))  # line endings kept as is
        for word, n in find_leaks(text, set(terms) | set(CANARIES)).items():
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
