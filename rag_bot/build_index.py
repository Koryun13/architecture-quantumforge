"""Task 3: build the FAISS vector index over the knowledge base.

Run: python -m rag_bot.build_index
Output: index/index.faiss, index/index.pkl (docstore with metadata) and index/index_stats.json.
"""
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document

from .config import ROOT, settings
from .embeddings import get_embeddings

# Task 5: the "malicious" document is indexed exactly like regular articles
EXTRA_DIRS = [ROOT / "data" / "malicious"]

LINE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n|$)")
HEADING = re.compile(r"(#{1,6})[ \t]+(.*?)[ \t#]*$")
# a sentence ends with . ! ? (plus closing quotes/brackets) followed by whitespace or end of line
SENTENCE = re.compile(r"\S.*?(?:[.!?]+[\"')\]]*(?=\s)|$)")


def read_source(path: Path) -> str:
    """The file text exactly as on disk (no newline translation), so offsets are file positions."""
    return path.read_bytes().decode("utf-8")


def load_documents() -> list[Document]:
    docs = []
    paths = sorted(settings.kb_dir.glob("*.md")) + sorted(
        p for d in EXTRA_DIRS if d.exists() for p in d.glob("*.txt"))
    for path in paths:
        text = read_source(path)
        first = text.lstrip().splitlines()[0] if text.strip() else path.stem
        title = first.lstrip("# ").strip() if first.startswith("#") else path.stem
        docs.append(Document(page_content=text, metadata={
            "source": path.relative_to(ROOT).as_posix(), "title": title}))
    return docs


@dataclass(frozen=True)
class Unit:
    """A sentence or a heading line: [start, end) span in the source text."""
    start: int
    end: int
    words: int
    section: str
    heading: bool


def split_units(text: str, title: str) -> list[Unit]:
    units, section = [], "Overview"
    for m in LINE.finditer(text):
        raw = m.group()
        if not raw:
            break
        line = raw.rstrip("\r\n")
        if h := HEADING.fullmatch(line):
            name = h.group(2).strip()
            if not (len(h.group(1)) == 1 and name == title):  # the title line is already in every chunk header
                section = name
                units.append(Unit(m.start(), m.start() + len(line), len(name.split()), section, True))
        else:
            for s in SENTENCE.finditer(line):
                units.append(Unit(m.start() + s.start(), m.start() + s.end(), len(s.group().split()),
                                  section, False))
    return units


def _words(units: list[Unit]) -> int:
    return sum(u.words for u in units)


def pack_units(units: list[Unit]) -> list[list[Unit]]:
    """Greedy packing of sentences into chunks of chunk_min_words..chunk_max_words words.

    * a chunk is closed once it reaches chunk_target_words;
    * a section heading closes the current chunk only if it already has chunk_min_words,
      otherwise short sections are merged with the next ones instead of becoming tiny chunks;
    * consecutive chunks inside a section share up to chunk_overlap_words of trailing sentences;
    * a short tail of the document is merged into (or rebalanced with) the previous chunk.
    """
    lo, target, hi = settings.chunk_min_words, settings.chunk_target_words, settings.chunk_max_words
    chunks: list[list[Unit]] = []
    cur: list[Unit] = []
    overlap: list[Unit] = []

    def close() -> None:
        nonlocal cur, overlap
        chunks.append(cur)
        overlap, n = [], 0
        for u in reversed(cur):
            if u.heading or n + u.words > settings.chunk_overlap_words:
                break
            overlap.insert(0, u)
            n += u.words
        cur = []

    for u in units:
        if u.heading:
            if _words(cur) >= lo:
                close()
            overlap = []  # never carry text from the previous section over a heading
            cur.append(u)
            continue
        if not cur:
            cur = list(overlap)
        elif _words(cur) + u.words > hi and _words(cur) >= lo:
            close()
            cur = list(overlap)
        cur.append(u)
        if _words(cur) >= target:
            close()
    while cur and cur[-1].heading:
        cur.pop()
    if any(not u.heading for u in cur[len(overlap):]):
        chunks.append(cur)

    if len(chunks) > 1 and _words(chunks[-1]) < lo:
        tail = chunks.pop()
        merged = sorted(set(chunks.pop()) | set(tail), key=lambda u: u.start)
        if _words(merged) <= hi + lo // 2:
            chunks.append(merged)
        else:  # too long for one chunk: split at the sentence boundary nearest to the middle
            half, acc, cut = _words(merged) / 2, 0, 1
            for i, u in enumerate(merged):
                acc += u.words
                if acc >= half:
                    cut = i + 1
                    break
            chunks += [merged[:cut], merged[cut:]]
    return chunks


def split_documents(docs: list[Document]) -> list[Document]:
    """Chunking (Task 3): sentence-level packing that respects article sections.

    Each chunk is an exact slice of the source file: page_content = header line + text,
    where text == file[start_index:end_index]. The header "Article — Section[ / Section]"
    keeps the chunk meaningful outside the article.
    """
    chunks = []
    for doc in docs:
        title, text = doc.metadata["title"], doc.page_content
        for n, group in enumerate(pack_units(split_units(text, title)), start=1):
            start, end = group[0].start, group[-1].end
            sections = list(dict.fromkeys(u.section for u in group))
            chunks.append(Document(
                page_content=f"{title} — {' / '.join(sections)}\n{text[start:end]}",
                metadata={
                    **doc.metadata,
                    "section": sections[0],
                    "chunk_id": f"{Path(doc.metadata['source']).stem}#{n}",
                    "start_index": start,  # character offset in the source file (for citations)
                    "end_index": end,
                    "words": len(text[start:end].split()),
                }))
    return chunks


def build() -> dict:
    t0 = time.perf_counter()
    docs = load_documents()
    chunks = split_documents(docs)
    embeddings = get_embeddings()
    t1 = time.perf_counter()
    store = FAISS.from_documents(chunks, embeddings,
                                 distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)
    t2 = time.perf_counter()
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    store.save_local(str(settings.index_dir), index_name="index")

    words = [c.metadata["words"] for c in chunks]
    stats = {
        "embedding_model": settings.embedding_model,
        "embedding_dim": store.index.d,
        "documents": len(docs),
        "chunks": len(chunks),
        "chunk_words": {"min": settings.chunk_min_words, "target": settings.chunk_target_words,
                        "max": settings.chunk_max_words, "overlap": settings.chunk_overlap_words},
        "avg_words_per_chunk": round(sum(words) / len(words), 1),
        "min_words_per_chunk": min(words),
        "max_words_per_chunk": max(words),
        "chunks_under_min_words": sum(w < settings.chunk_min_words for w in words),
        "embedding_seconds": round(t2 - t1, 2),
        "total_seconds": round(time.perf_counter() - t0, 2),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (settings.index_dir / "index_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
