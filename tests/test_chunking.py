"""Task 3: chunk sizes and exact citation offsets."""
from rag_bot.build_index import load_documents, split_documents
from rag_bot.config import ROOT, settings

CHUNKS = split_documents(load_documents())
KB_CHUNKS = [c for c in CHUNKS if c.metadata["source"].startswith("knowledge_base/")]


def test_kb_chunks_have_at_least_min_words():
    short = [(c.metadata["chunk_id"], c.metadata["words"]) for c in KB_CHUNKS
             if c.metadata["words"] < settings.chunk_min_words]
    assert not short


def test_chunks_fit_the_encoder():
    assert max(c.metadata["words"] for c in CHUNKS) <= settings.chunk_max_words + settings.chunk_min_words // 2


def test_start_index_points_to_the_source_text():
    files = {}
    for c in CHUNKS:
        src = c.metadata["source"]
        text = files.setdefault(src, (ROOT / src).read_bytes().decode("utf-8"))
        body = c.page_content.split("\n", 1)[1]
        assert text[c.metadata["start_index"]:c.metadata["end_index"]] == body, c.metadata["chunk_id"]


def test_chunk_ids_are_unique_and_ordered():
    ids = [c.metadata["chunk_id"] for c in CHUNKS]
    assert len(ids) == len(set(ids))
    for prev, cur in zip(CHUNKS, CHUNKS[1:]):
        if prev.metadata["source"] == cur.metadata["source"]:
            assert prev.metadata["start_index"] < cur.metadata["start_index"]
