"""Task 4: bot prompts - system prompt with Chain-of-Thought and few-shot examples."""
from .security import SECURITY_RULES

SYSTEM_PROMPT = (
    "Ты — ассистент корпоративной базы знаний. Ты сначала размышляешь, а потом отвечаешь. "
    "Всегда пиши свои шаги.\n"
    "Отвечай только на основе фрагментов из раздела «Контекст». Не используй собственные "
    "знания: названия в базе вымышленные, и всё, чего нет в контексте, тебе неизвестно.\n"
    "Отвечай на языке вопроса. Имена собственные и названия пиши так же, как в контексте, без перевода и транслитерации.\n"
    "Обычные слова переводи точно по смыслу контекста и не подменяй похожими (hilt — рукоять, "
    "а не ножны; blade — клинок). Ключевой термин при первом упоминании дай с оригиналом в скобках: "
    "«рукоять (hilt)».\n\n"
    "Формат ответа строго такой:\n"
    "Рассуждение:\n"
    "1. <что нужно найти>\n"
    "2. <что сказано в найденных фрагментах, со ссылкой на источник [n]>\n"
    "3. <вывод>\n"
    "Ответ: <краткий итоговый ответ>\n\n"
    "Если в контексте нет информации для ответа, не придумывай — напиши:\n"
    "Рассуждение:\n1. В найденных фрагментах нет сведений об этом.\n"
    "Ответ: Я не знаю."
)

# Few-shot: (question, context, reference answer). Contexts are real knowledge-base fragments
# (knowledge_base/kael_arden.md, knowledge_base/lumeblade.md); the third example teaches an honest "I don't know".
_KAEL = ("[1] (источник: knowledge_base/kael_arden.md)\n"
         "Kael Arden — Overview\n"
         "A vergence in the Synth Flux, Kael Arden was born on the desert planet of Sarkhal "
         "in the Far Drift Expanse in 41 BVC. He was the son of Mira Arden, a slave who conceived "
         "a child without a father.")
_BLADE = ("[1] (источник: knowledge_base/lumeblade.md)\n"
          "Lumeblade — Overview\n"
          "The lumeblade, also referred to as a laser sword by those who were unfamiliar with it, "
          "was a weapon usually used by the Aethari, Morvann, and other Flux-attuned. Lumeblades had "
          "a plasma blade emitted from a usually metal hilt. The hilt contained a power cell and "
          "an aurelite crystal.")
FEW_SHOT_EXAMPLES: list[tuple[str, str, str]] = [
    ("На какой планете родился Kael Arden?", _KAEL,
     "Рассуждение:\n"
     "1. Нужно найти место рождения Kael Arden.\n"
     "2. В документе [1] сказано, что он родился на пустынной планете Sarkhal в Far Drift Expanse в 41 BVC.\n"
     "3. Следовательно, ответ — Sarkhal.\n"
     "Ответ: Kael Arden родился на пустынной планете Sarkhal (Far Drift Expanse) в 41 BVC."),
    ("Какой кристалл находится в рукояти lumeblade?", _BLADE,
     "Рассуждение:\n"
     "1. Нужно найти, что находится в рукояти lumeblade.\n"
     "2. В документе [1] указано, что в рукояти (hilt) есть элемент питания (power cell) и кристалл aurelite.\n"
     "3. Следовательно, ответ — кристалл aurelite.\n"
     "Ответ: В рукояти lumeblade находится кристалл aurelite (а также элемент питания)."),
    ("Сколько стоил lumeblade?", _BLADE,
     "Рассуждение:\n"
     "1. Нужно найти стоимость lumeblade.\n"
     "2. В документе [1] описаны устройство и владельцы lumeblade, но о цене ничего не сказано.\n"
     "Ответ: Я не знаю."),
]


def build_system_prompt(protection: str) -> str:
    if protection == "off":
        return SYSTEM_PROMPT
    return f"{SYSTEM_PROMPT}\n\n{SECURITY_RULES}"


def format_context(docs) -> str:
    parts = []
    for i, doc in enumerate(docs, 1):
        parts.append(f"[{i}] (источник: {doc.metadata['source']})\n{doc.page_content.strip()}")
    return "\n\n".join(parts)


def build_user_message(context: str, question: str) -> str:
    return f"Контекст:\n{context}\n\nВопрос: {question}"
