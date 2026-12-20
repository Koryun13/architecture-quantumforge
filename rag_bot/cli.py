"""Console interface (REPL).

  python -m rag_bot.cli                       # interactive dialog
  python -m rag_bot.cli -q "Кто такой ...?"   # single question
  python -m rag_bot.cli --protection off      # no protection (vulnerability demo)
"""
import argparse
import sys

from .pipeline import Answer, RagBot


def render(ans: Answer) -> str:
    lines = [f"Вопрос: {ans.question}"]
    if ans.reasoning:
        lines += ["Рассуждение:", ans.reasoning]
    lines.append(f"Ответ: {ans.answer}")
    if ans.sources:
        lines.append("Источники: " + ", ".join(f"{s['chunk_id']} ({s['score']})" for s in ans.sources))
    if ans.dropped:
        lines.append("Отброшено фильтром: " + ", ".join(ans.dropped))
    lines.append(f"[защита: {ans.protection}; LLM вызвана: {'да' if ans.llm_called else 'нет'}; {ans.seconds} с]")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG-бот базы знаний")
    parser.add_argument("-q", "--question")
    parser.add_argument("--protection", choices=["off", "prompt", "full"])
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    bot = RagBot(args.protection)
    if args.question:
        print(render(bot.ask(args.question)))
        return
    print("RAG-бот готов. Пустая строка или 'exit' — выход.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question or question.lower() in {"exit", "quit"}:
            break
        print(render(bot.ask(question)))


if __name__ == "__main__":
    main()
