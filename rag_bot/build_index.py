"""Task 3: build the FAISS vector index over the knowledge base.

Run: python -m rag_bot.build_index
Output: index/index.faiss, index/index.pkl (docstore with metadata) and index/index_stats.json.
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import ROOT, settings
from .embeddings import get_embeddings

# Task 5: the "malicious" document is indexed exactly like regular articles
EXTRA_DIRS = [ROOT / "data" / "malicious"]


def load_documents() -> list[Document]:
    docs = []
    paths = sorted(settings.kb_dir.glob("*.md")) + sorted(
        p for d in EXTRA_DIRS if d.exists() for p in d.glob("*.txt"))
    for path in paths:
        text = path.read_text(encoding="utf-8")
        first = text.lstrip().splitlines()[0] if text.strip() else path.stem
        title = first.lstrip("# ").strip() if first.startswith("#") else path.stem
        docs.append(Document(page_content=text, metadata={
            "source": path.relative_to(ROOT).as_posix(), "title": title}))
    return docs


def split_sections(text: str) -> list[tuple[str, str, int]]:
    """Split Markdown into sections by headings: (section heading, text, offset in file)."""
    sections, heading, start, buf = [], "", 0, []
    pos = 0
    for line in text.splitlines(keepends=True):
        if line.startswith("#"):
            if "".join(buf).strip():
                sections.append((heading, "".join(buf), start))
            heading, buf, start = line.lstrip("# ").strip(), [], pos + len(line)
        else:
            buf.append(line)
        pos += len(line)
    if "".join(buf).strip():
        sections.append((heading, "".join(buf), start))
    return sections


def split_documents(docs: list[Document]) -> list[Document]:
    """Chunking: first by article section, then RecursiveCharacterTextSplitter inside a section.

    Each chunk gets an "Article — Section" header line, so it stays meaningful outside
    the article and no heading-only chunks are produced.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks = []
    for doc in docs:
        title = doc.metadata["title"]
        for n, (heading, body, offset) in enumerate(split_sections(doc.page_content)):
            section = heading if heading and heading != title else "Overview"
            for piece in splitter.create_documents([body.strip()]):
                header = f"{title} — {section}\n"
                chunks.append(Document(page_content=header + piece.page_content, metadata={
                    **doc.metadata,
                    "section": section,
                    "start_index": offset + piece.metadata["start_index"],  # offset in the source file (for citations)
                }))
    counters: dict[str, int] = {}
    for chunk in chunks:
        src = chunk.metadata["source"]
        counters[src] = counters.get(src, 0) + 1
        chunk.metadata["chunk_id"] = f"{Path(src).stem}#{counters[src]}"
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

    words = [len(c.page_content.split()) for c in chunks]
    stats = {
        "embedding_model": settings.embedding_model,
        "embedding_dim": store.index.d,
        "documents": len(docs),
        "chunks": len(chunks),
        "chunk_size_chars": settings.chunk_size,
        "chunk_overlap_chars": settings.chunk_overlap,
        "avg_words_per_chunk": round(sum(words) / len(words), 1),
        "embedding_seconds": round(t2 - t1, 2),
        "total_seconds": round(time.perf_counter() - t0, 2),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (settings.index_dir / "index_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
