"""Task 3: sample index query without the LLM - prints the found chunks and their scores.

  python -m rag_bot.search "Кто построил Void Core?" -k 3
"""
import argparse
import sys

from langchain_community.vectorstores import FAISS

from .config import settings
from .embeddings import get_embeddings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="+")
    parser.add_argument("-k", type=int, default=3)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    store = FAISS.load_local(str(settings.index_dir), get_embeddings(), index_name="index",
                             allow_dangerous_deserialization=True)
    for query in args.query:
        print(f"\n=== Запрос: {query}")
        for doc, score in store.similarity_search_with_score(query, k=args.k):
            m = doc.metadata
            text = doc.page_content.replace("\n", " ")
            print(f"[{score:.3f}] {m['chunk_id']} ({m['source']}, позиция {m['start_index']})\n    {text[:260]}...")


if __name__ == "__main__":
    main()
