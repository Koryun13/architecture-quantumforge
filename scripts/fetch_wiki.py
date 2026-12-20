"""Task 2, step 2: download and clean Wookieepedia (starwars.fandom.com) articles.

For every page in scripts/pages.json the HTML is fetched through the MediaWiki API;
infoboxes, tables, footnotes, quotes and service sections are removed.
Output: one Markdown file per entity in data/raw/ (not committed: the repo
keeps only the anonymized knowledge_base/).
"""
import json
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
API = "https://starwars.fandom.com/api.php"
OUT = ROOT / "data" / "raw"
MAX_WORDS = 1300  # character articles are huge: keep the intro and main sections

STOP_SECTIONS = {
    "behind the scenes", "appearances", "non-canon appearances", "sources",
    "notes and references", "external links", "bibliography", "collections",
}
DROP_SELECTORS = [
    "aside", "table", "sup", ".quote", ".toc", "figure", ".thumb", ".navbox",
    ".mw-editsection", "style", "script", ".noprint", ".hatnote", "#title-eraicons",
]


def slugify(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")


def fetch_html(title: str) -> tuple[str, str]:
    params = {"action": "parse", "page": title, "prop": "text", "format": "json",
              "formatversion": 2, "redirects": 1}
    resp = requests.get(API, params=params, timeout=30,
                        headers={"User-Agent": "kb-builder/0.1 (educational project)"})
    resp.raise_for_status()
    data = resp.json()["parse"]
    return data["title"], data["text"]


def html_to_markdown(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    root = soup.find(class_="mw-parser-output") or soup
    for sel in DROP_SELECTORS:
        for node in root.select(sel):
            node.decompose()

    lines: list[str] = []
    words = 0
    for node in root.find_all(["h2", "h3", "p", "ul"], recursive=False):
        text = node.get_text(" ", strip=True)
        text = re.sub(r"\[\d+\]|\[source\]", "", text)
        text = re.sub(r"\s+([,.;:!?)])", r"\1", re.sub(r"\s+", " ", text)).strip()
        text = re.sub(r"(\w) -(\w)", r"\1-\2", text)          # "planet -destroying"
        text = re.sub(r'" ([^"]*?) "', r'"\1"', text)     # " Ani " -> "Ani"
        text = re.sub(r" ' s\b", "'s", text)                  # "Falcon ' s" -> "Falcon's"
        if not text:
            continue
        if node.name in ("h2", "h3"):
            if text.lower() in STOP_SECTIONS:
                break
            lines.append(("## " if node.name == "h2" else "### ") + text)
            continue
        if node.name == "ul":
            items = [li.get_text(" ", strip=True) for li in node.find_all("li", recursive=False)]
            text = "\n".join(f"- {i}" for i in items if i)
        lines.append(text)
        words += len(text.split())
        if words >= MAX_WORDS:
            break
    # drop headings that have no text after them
    cleaned = [l for i, l in enumerate(lines)
               if not (l.startswith("#") and (i + 1 == len(lines) or lines[i + 1].startswith("#")))]
    return "\n\n".join(cleaned)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pages = json.loads((ROOT / "scripts" / "pages.json").read_text(encoding="utf-8"))
    for title in pages:
        real_title, html = fetch_html(title)
        body = html_to_markdown(html)
        path = OUT / f"{slugify(real_title)}.md"
        path.write_text(f"# {real_title}\n\n{body}\n", encoding="utf-8")
        print(f"{real_title:45s} {len(body.split()):5d} words -> {path.name}")
        time.sleep(0.5)  # be gentle with the API


if __name__ == "__main__":
    sys.exit(main())
