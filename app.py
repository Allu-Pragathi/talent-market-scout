import base64
import hmac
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
from langgraph.types import Command
from openai import APIError
from pydantic import BaseModel, Field, SecretStr

from scout.brief import MarketBrief, render_markdown
from scout.graph import build_graph
from scout.jobs import JobsClient

ROOT = Path(__file__).resolve().parent
if not os.getenv("VERCEL"):
    load_dotenv(ROOT / ".env")
LOCAL_CHECKPOINT_KEY = Fernet.generate_key()
app = FastAPI(title="Talent Market Scout", docs_url=None, redoc_url=None, openapi_url=None)


class RunInput(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    resume_token: str | None = Field(default=None, max_length=300_000)
    gemini_key: SecretStr | None = None
    firecrawl_key: SecretStr | None = None
    access_code: SecretStr | None = None


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    return HTMLResponse((ROOT / "scout" / "web.html").read_text(encoding="utf-8"),
                        headers={"Cache-Control": "no-store"})


@app.get("/api/settings")
def settings() -> dict:
    access_code = bool(os.getenv("SCOUT_ACCESS_CODE"))
    public_host = bool(os.getenv("VERCEL"))
    return {
        "managed": bool(os.getenv("GEMINI_API_KEY") and (access_code or not public_host)),
        "access_code_required": access_code,
    }


def checkpoint_cipher() -> Fernet:
    key = os.getenv("SCOUT_WEB_SECRET")
    if not key and os.getenv("VERCEL"):
        raise HTTPException(503, "The host has not configured web checkpoints.")
    return Fernet(key.encode() if key else LOCAL_CHECKPOINT_KEY)


def credentials(payload: RunInput) -> tuple[str, str | None]:
    configured = os.getenv("SCOUT_ACCESS_CODE")
    if configured:
        supplied = payload.access_code.get_secret_value() if payload.access_code else ""
        if not hmac.compare_digest(supplied.encode(), configured.encode()):
            raise HTTPException(403, "Enter the correct demo access code.")
    gemini = payload.gemini_key.get_secret_value().strip() if payload.gemini_key else ""
    firecrawl = payload.firecrawl_key.get_secret_value().strip() if payload.firecrawl_key else ""
    if configured or not os.getenv("VERCEL"):
        gemini = gemini or os.getenv("GEMINI_API_KEY", "").strip()
        firecrawl = firecrawl or os.getenv("FIRECRAWL_API_KEY", "").strip()
    if not gemini:
        raise HTTPException(400, "Enter a Gemini API key to run the agent.")
    return gemini, firecrawl or None


def web_model(key: str) -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv("SCOUT_GEMINI_MODEL", "gemini-3.1-flash-lite"),
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key=key, timeout=18, max_retries=0, use_responses_api=False,
    )


@app.post("/api/run")
def run(payload: RunInput) -> dict:
    text = payload.text.strip()
    if not text:
        raise HTTPException(400, "Enter a hiring request or an answer.")
    gemini, firecrawl = credentials(payload)
    cipher = checkpoint_cipher()
    try:
        with closing(sqlite3.connect(":memory:", check_same_thread=False)) as database, httpx.Client(timeout=9) as http:
            thread = uuid4().hex
            if payload.resume_token:
                saved = json.loads(cipher.decrypt(payload.resume_token.encode(), ttl=3600))
                thread = saved["thread"]
                database.deserialize(base64.b64decode(saved["checkpoint"]))
            config = {"configurable": {"thread_id": thread}, "recursion_limit": 30}
            graph = build_graph(web_model(gemini), JobsClient(http, "youth4work"),
                                firecrawl_key=firecrawl, checkpointer=SqliteSaver(database))
            response = graph.invoke(Command(resume=text) if payload.resume_token else {"original_request": text}, config)
            if response.get("__interrupt__"):
                saved = {"thread": thread, "checkpoint": base64.b64encode(database.serialize()).decode()}
                token = cipher.encrypt(json.dumps(saved).encode()).decode()
                return {"status": "clarification", "questions": response["__interrupt__"][0].value["questions"],
                        "resume_token": token}
            brief = MarketBrief.model_validate(response["brief"])
            return {"status": "complete", "brief": brief.model_dump(mode="json"), "markdown": render_markdown(brief)}
    except InvalidToken:
        raise HTTPException(400, "This paused run has expired or is invalid. Start a new search.") from None
    except APIError as error:
        status = getattr(error, "status_code", None)
        if status in {400, 401, 403, 429}:
            raise HTTPException(400, "Gemini rejected the request. Check the API key, model access, and quota.") from None
        raise HTTPException(502, "Gemini is temporarily unavailable. Try again.") from None
    except GraphRecursionError:
        raise HTTPException(400, "The request remained ambiguous. Start a new search with a role and city.") from None
