import base64
import atexit
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import httpx
from cryptography.fernet import Fernet, InvalidToken
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.store.sqlite import SqliteStore
from langgraph.types import Command
from openai import APIError
from pydantic import BaseModel, Field

from scout.brief import MarketBrief, render_markdown
from scout.graph import build_graph
from scout.jobs import JobsClient
from scout.preferences import create_preference_store
from scout.structured import MalformedStructuredOutputError

ROOT = Path(__file__).resolve().parent
if not os.getenv("VERCEL"):
    load_dotenv(ROOT / ".env")
LOCAL_CHECKPOINT_KEY = Fernet.generate_key()
app = FastAPI(title="Talent Market Scout", docs_url=None, redoc_url=None, openapi_url=None)
WEB_STORE: SqliteStore = create_preference_store(
    ":memory:" if os.getenv("VERCEL") else ROOT / "runs" / "preferences.sqlite3"
)
atexit.register(WEB_STORE.conn.close)


class RunInput(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    resume_token: str | None = Field(default=None, max_length=300_000)
    client_id: str = Field(default="local-browser", min_length=1, max_length=100)


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    return HTMLResponse((ROOT / "scout" / "web.html").read_text(encoding="utf-8"),
                        headers={"Cache-Control": "no-store"})


def checkpoint_cipher() -> Fernet:
    key = os.getenv("SCOUT_WEB_SECRET")
    if not key and os.getenv("VERCEL"):
        raise HTTPException(503, "The host has not configured web checkpoints.")
    return Fernet(key.encode() if key else LOCAL_CHECKPOINT_KEY)


def credentials() -> tuple[str, str | None]:
    gemini = os.getenv("GEMINI_API_KEY", "").strip()
    firecrawl = os.getenv("FIRECRAWL_API_KEY", "").strip()
    if not gemini:
        raise HTTPException(503, "The host has not configured the Gemini API key.")
    return gemini, firecrawl or None


def web_model(key: str) -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv("SCOUT_GEMINI_MODEL", "gemini-3.1-flash-lite"),
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key=key, timeout=6, max_retries=0, use_responses_api=False,
    )


@app.post("/api/run")
def run(payload: RunInput) -> dict:
    text = payload.text.strip()
    if not text:
        raise HTTPException(400, "Enter a hiring request or an answer.")
    gemini, firecrawl = credentials()
    cipher = checkpoint_cipher()
    try:
        with closing(sqlite3.connect(":memory:", check_same_thread=False)) as database, httpx.Client(timeout=2.5) as http:
            thread = uuid4().hex
            if payload.resume_token:
                saved = json.loads(cipher.decrypt(payload.resume_token.encode(), ttl=3600))
                thread = saved["thread"]
                database.deserialize(base64.b64decode(saved["checkpoint"]))
            config = {"configurable": {"thread_id": thread, "user_id": payload.client_id}, "recursion_limit": 30}
            graph = build_graph(web_model(gemini), JobsClient(http, "multi"),
                                firecrawl_key=firecrawl, checkpointer=SqliteSaver(database), store=WEB_STORE)
            response = graph.invoke(Command(resume=text) if payload.resume_token else {"original_request": text}, config)
            if response.get("__interrupt__"):
                saved = {"thread": thread, "checkpoint": base64.b64encode(database.serialize()).decode()}
                token = cipher.encrypt(json.dumps(saved).encode()).decode()
                paused = response["__interrupt__"][0].value
                if paused.get("kind") == "plan_approval":
                    return {"status": "plan_approval", "plan": paused["plan"], "instructions": paused["instructions"],
                            "resume_token": token}
                return {"status": "clarification", "questions": paused["questions"], "resume_token": token}
            brief = MarketBrief.model_validate(response["brief"])
            return {"status": "complete", "brief": brief.model_dump(mode="json"), "markdown": render_markdown(brief)}
    except InvalidToken:
        raise HTTPException(400, "This paused run has expired or is invalid. Start a new search.") from None
    except MalformedStructuredOutputError as error:
        raise HTTPException(502, str(error)) from None
    except APIError as error:
        status = getattr(error, "status_code", None)
        if status in {400, 401, 403, 429}:
            raise HTTPException(400, "Gemini rejected the request. Check the API key, model access, and quota.") from None
        raise HTTPException(502, "Gemini is temporarily unavailable. Try again.") from None
    except GraphRecursionError:
        raise HTTPException(400, "The request remained ambiguous. Start a new search with a role and city.") from None
    except ValueError as error:
        raise HTTPException(400, str(error)) from None
