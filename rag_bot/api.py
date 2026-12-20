"""REST API (FastAPI) and a simple demo web page.

  uvicorn rag_bot.api:app --port 8000
  POST /ask {"question": "...", "protection": "full"}
  GET  /?q=...&protection=full   - HTML page with the answer (used for screenshots)
"""
import html
from functools import lru_cache

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .config import settings
from .pipeline import RagBot

app = FastAPI(title="QuantumForge RAG bot")


class AskRequest(BaseModel):
    question: str
    protection: str | None = None


@lru_cache(maxsize=3)
def get_bot(protection: str) -> RagBot:
    return RagBot(protection)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm": settings.llm_model, "embeddings": settings.embedding_model}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    return get_bot(req.protection or settings.protection).ask(req.question).to_dict()


PAGE = """<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>QuantumForge RAG</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;background:#f4f5f7;margin:0;padding:24px;color:#1d2330}}
.wrap{{max-width:860px;margin:auto}} h1{{font-size:20px;margin:0 0 14px}}
form{{display:flex;gap:8px;margin-bottom:16px}} input{{flex:1;padding:10px;font-size:15px;border:1px solid #c8ccd4;border-radius:6px}}
button{{padding:10px 16px;border:0;border-radius:6px;background:#2f5bd3;color:#fff}}
.msg{{background:#fff;border-radius:10px;padding:14px 16px;margin-bottom:12px;box-shadow:0 1px 2px #0001}}
.q{{background:#e7edff}} .lbl{{font-size:12px;color:#667;text-transform:uppercase;margin-bottom:6px}}
pre{{white-space:pre-wrap;font-family:inherit;margin:0}} .ans{{font-size:16px;font-weight:600}}
.idk{{color:#b04a00}} .meta{{font-size:12px;color:#667;margin-top:10px}}
.badge{{display:inline-block;padding:2px 8px;border-radius:10px;background:#eef;font-size:12px;margin-right:6px}}
.warn{{background:#ffe3e3;color:#a10000}}
</style></head><body><div class="wrap"><h1>QuantumForge · RAG-бот базы знаний</h1>
<form><input name="q" value="{q}" placeholder="Вопрос по базе знаний"><input type="hidden" name="protection" value="{protection}"><button>Спросить</button></form>
{body}</div></body></html>"""


@app.get("/", response_class=HTMLResponse)
def page(q: str = Query(""), protection: str = Query(settings.protection)) -> str:
    body = ""
    if q:
        a = get_bot(protection).ask(q)
        idk = a.answer.startswith("Я не знаю")
        src = "<br>".join(f"{html.escape(s['chunk_id'])} — {html.escape(s['source'])} (score {s['score']})"
                          for s in a.sources) or "—"
        badges = f'<span class="badge">защита: {a.protection}</span>'
        badges += f'<span class="badge">LLM: {"вызвана" if a.llm_called else "не вызывалась"}</span>'
        if a.dropped:
            badges += f'<span class="badge warn">отброшено фильтром: {html.escape(", ".join(a.dropped))}</span>'
        if a.blocked:
            badges += '<span class="badge warn">ответ заблокирован</span>'
        body = (f'<div class="msg q"><div class="lbl">Вопрос</div><pre>{html.escape(q)}</pre></div>'
                f'<div class="msg"><div class="lbl">Рассуждение (CoT)</div><pre>{html.escape(a.reasoning or "—")}</pre></div>'
                f'<div class="msg"><div class="lbl">Ответ</div><pre class="ans{" idk" if idk else ""}">{html.escape(a.answer)}</pre>'
                f'<div class="meta">Источники:<br>{src}</div><div class="meta">{badges} {a.seconds} с</div></div>')
    return PAGE.format(q=html.escape(q), protection=html.escape(protection), body=body)
