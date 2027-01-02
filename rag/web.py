"""The demo page: python -m rag.web, then open http://localhost:8000. Only this computer can open it, unless PAGE_HOSTS is set."""
import argparse
import os
import threading
from datetime import date
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from rag.answer import LONGEST_QUESTION, Answerer, dates
from rag.llm import LLM
from rag.search import Searcher, load_records
from rag.status import EARLIEST

PAGE = Path(__file__).parent / "page.html"
EARLY = " A bank may adopt it earlier."


class Question(BaseModel):
    question: str
    entity: Literal["bank", "nbfc"]
    as_of: date


def explain(result):
    """The heading and the note for each kind of result."""
    if result.status == "answered":
        return "Answer", "The quotes are word for word, but nothing has checked that they support this answer."
    if result.status == "future_only":
        starts = ", ".join(sorted({c["start_date"] for c in result.citations}))
        early = EARLY if any(c["early_adoption"] for c in result.citations) else ""
        return (f"No rule in force on this date answers this. A rule that starts on {starts} does.",
                f"This is a future rule, not today's.{early}")
    if result.status == "not_found":
        return "Not found in the documents", "The search may have missed it, so check the closest paragraphs below."
    if result.status == "not_verified":
        return "Answer hidden", f"The AI's answer failed a check, so it is not shown: {result.reason}."
    return "No answer could be made", result.reason


def paragraph(r):
    return {"paragraph": r["paragraph"], "title": r["title"], "dates": dates(r), "url": r["url"],
            "parent_text": Searcher.parent_text(r), "full_text": r["text"]}


def view(result):
    """What the page may see. The hidden draft of a blocked answer is left out."""
    heading, note = explain(result)
    return {
        "status": result.status, "as_of": result.as_of.isoformat(), "heading": heading, "note": note,
        "text": result.text,
        "citations": [{**paragraph(c), "quote": c["quote"]} for c in result.citations],
        "closest": [] if result.citations else [paragraph(r) for r in result.closest[:3]],
        "coming_up": [{**paragraph(r), "kind": r["kind"], "start": r["start_date"],
                       "early": EARLY.strip() if r["early_adoption"] else ""} for r in result.coming_up],
        "missing": [r["paragraph"] for r in result.missing],
    }


def hosts(environment):
    """The addresses the page answers on: this computer, and any in PAGE_HOSTS, such as *.vercel.app."""
    return ["localhost", "127.0.0.1", *filter(None, map(str.strip, environment.get("PAGE_HOSTS", "").split(",")))]


def create_app(answerer, allowed=("localhost", "127.0.0.1")):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed))
    one_at_a_time = threading.Lock()        # the free limits are for one question at a time

    @app.get("/", response_class=HTMLResponse)
    def page():
        return PAGE.read_text(encoding="utf-8")

    @app.post("/ask")
    def ask(asked: Question):
        if not 1 <= len(asked.question.strip()) <= LONGEST_QUESTION:
            raise HTTPException(400, f"Ask a question of 1 to {LONGEST_QUESTION} characters.")
        if asked.as_of < EARLIEST:
            raise HTTPException(400, f"The rules saved here start on {EARLIEST}. Pick that day or a later one.")
        with one_at_a_time:
            return view(answerer.answer(asked.question, asked.entity, asked.as_of))

    return app


def options(arguments, environment):
    parser = argparse.ArgumentParser(prog="python -m rag.web", description="Open the demo page.")
    parser.add_argument("--host", default="127.0.0.1", help="Docker needs 0.0.0.0")
    parser.add_argument("--port", type=int, default=int(environment.get("PORT") or 8000))
    return parser.parse_args(arguments)


def main(arguments=None):
    a = options(arguments, os.environ)
    searcher = Searcher(load_records())
    searcher.warm_up()
    print(f"Open http://localhost:{a.port} in your browser. Press Ctrl+C to stop.", flush=True)
    uvicorn.run(create_app(Answerer(searcher, LLM()), hosts(os.environ)), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
