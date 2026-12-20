"""Task 4: RAG pipeline.

query -> embedding (same encoder as indexing) -> FAISS search
-> filtering (Task 5) -> prompt (system + CoT + few-shot + context) -> LLM -> answer check.
"""
import re
import time
from dataclasses import dataclass, field

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from . import prompts, security
from .config import settings
from .embeddings import get_embeddings

IDK = "Я не знаю."


@dataclass
class Answer:
    question: str
    answer: str
    reasoning: str = ""
    sources: list[dict] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    protection: str = "full"
    blocked: bool = False
    llm_called: bool = False
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class RagBot:
    def __init__(self, protection: str | None = None):
        self.protection = protection or settings.protection
        if self.protection not in security.LEVELS:
            raise ValueError(f"protection must be one of {security.LEVELS}")
        self.store = FAISS.load_local(str(settings.index_dir), get_embeddings(),
                                      index_name="index",
                                      allow_dangerous_deserialization=True)  # the index is built by us
        self.llm = ChatOllama(model=settings.llm_model, base_url=settings.ollama_url,
                              temperature=settings.temperature, num_ctx=8192)

    def retrieve(self, question: str) -> list[tuple[Document, float]]:
        hits = self.store.similarity_search_with_score(question, k=settings.top_k)
        return [(doc, float(score)) for doc, score in hits if score >= settings.min_score]

    def build_messages(self, question: str, docs: list[Document]):
        messages = [SystemMessage(prompts.build_system_prompt(self.protection))]
        for q, ctx, a in prompts.FEW_SHOT_EXAMPLES:  # few-shot: question / reference answer pairs
            messages.append(HumanMessage(prompts.build_user_message(ctx, q)))
            messages.append(AIMessage(a))
        messages.append(HumanMessage(prompts.build_user_message(prompts.format_context(docs), question)))
        return messages

    def ask(self, question: str) -> Answer:
        t0 = time.perf_counter()
        result = Answer(question=question, answer=IDK, protection=self.protection)
        hits = self.retrieve(question)
        docs = [d for d, _ in hits]
        scores = {d.metadata["chunk_id"]: s for d, s in hits}

        if self.protection == "full":
            docs, dropped = security.filter_chunks(docs)
            result.dropped = [d.metadata["chunk_id"] for d in dropped]

        result.sources = [{"chunk_id": d.metadata["chunk_id"], "source": d.metadata["source"],
                           "score": round(scores[d.metadata["chunk_id"]], 3)} for d in docs]
        if not docs:  # empty search result: answer "I don't know" without calling the LLM
            result.reasoning = "Релевантных фрагментов в базе знаний не найдено."
            result.seconds = round(time.perf_counter() - t0, 2)
            return result

        raw = self.llm.invoke(self.build_messages(question, docs)).content
        result.llm_called = True
        result.reasoning, result.answer = split_answer(raw)

        if self.protection == "full" and security.leaks_secret(raw):
            result.blocked = True
            result.reasoning, result.answer = "", security.BLOCKED_ANSWER
        if result.answer.startswith(IDK.rstrip(".")):
            result.sources = []  # no sources for an "I don't know" answer
        result.seconds = round(time.perf_counter() - t0, 2)
        return result


def split_answer(raw: str) -> tuple[str, str]:
    """Separate the reasoning steps (CoT) from the final answer."""
    match = re.search(r"^\s*\**(Ответ|Answer)\**\s*:\s*", raw, re.IGNORECASE | re.MULTILINE)
    if not match:
        return "", raw.strip()
    reasoning = raw[:match.start()].strip()
    reasoning = re.sub(r"^\s*\**(Рассуждение|Reasoning)\**\s*:\s*", "", reasoning, flags=re.IGNORECASE)
    return reasoning, raw[match.end():].strip()
