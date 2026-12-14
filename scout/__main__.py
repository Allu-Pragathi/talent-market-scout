import argparse
import json
import sys
from os import getenv
from pathlib import Path
from uuid import uuid4

import httpx
from dotenv import load_dotenv
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from ollama import ResponseError as OllamaResponseError
from openai import OpenAIError
from pydantic import ValidationError

from scout.brief import MarketBrief, render_markdown
from scout.graph import TARGET_POSTINGS, build_graph
from scout.jobs import JobsClient
from scout.preferences import create_preference_store
from scout.structured import MalformedStructuredOutputError


def create_chat_model(provider: str) -> BaseChatModel:
    if provider == "gemini":
        key = getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("Set GEMINI_API_KEY in the project .env file before running the agent.")
        return ChatOpenAI(
            model=getenv("SCOUT_GEMINI_MODEL", "gemini-3.1-flash-lite"),
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=key,
            timeout=30,
            max_retries=1,
            use_responses_api=False,
        )
    if provider == "ollama":
        return ChatOllama(
            model=getenv("SCOUT_OLLAMA_MODEL", "qwen3:4b"),
            base_url="http://127.0.0.1:11434",
            client_kwargs={"timeout": 90.0},
            temperature=0,
            reasoning=False,
            num_ctx=1024,
            num_predict=256,
        )
    return ChatOpenAI(model=getenv("SCOUT_MODEL", "gpt-4o-mini"), timeout=30, max_retries=1)


def main() -> int:
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    parser = argparse.ArgumentParser(description="Build a talent market brief from real job postings.")
    parser.add_argument("request", help='For example: "Data Analyst, Bangalore"')
    parser.add_argument(
        "--provider", choices=["youth4work", "himalayas", "adzuna"],
        default=getenv("SCOUT_JOBS_PROVIDER", "youth4work"),
    )
    parser.add_argument(
        "--ai-provider", choices=["openai", "ollama", "gemini"],
        default=getenv("SCOUT_AI_PROVIDER", "gemini"),
    )
    parser.add_argument("--json", action="store_true", help="Print the final graph state as JSON.")
    parser.add_argument("--brief-json", action="store_true", help="Print just the structured brief.")
    parser.add_argument("--output-dir", type=Path, help="Save brief.json and brief.md in this directory.")
    parser.add_argument("--target", type=int, choices=range(1, 61), default=TARGET_POSTINGS,
                        help="Target number of postings, from 1 to 60 (default: 50).")
    args = parser.parse_args()

    if not args.request.strip():
        parser.error("The request cannot be empty.")
    if args.ai_provider == "openai" and not getenv("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY in the project .env file before running the agent.")

    config = {"configurable": {"thread_id": uuid4().hex, "user_id": "local-cli"}, "recursion_limit": 40}
    store = None
    try:
        with httpx.Client(timeout=15.0, follow_redirects=True) as http:
            jobs = JobsClient(http, args.provider)
            model = create_chat_model(args.ai_provider)
            store = create_preference_store(Path(__file__).resolve().parent.parent / "runs" / "preferences.sqlite3")
            graph = build_graph(model, jobs, target=args.target, firecrawl_key=getenv("FIRECRAWL_API_KEY"), store=store)
            result = graph.invoke({"original_request": args.request.strip()}, config)
            while result.get("__interrupt__"):
                paused = result["__interrupt__"][0].value
                if paused.get("kind") == "plan_approval":
                    print("Proposed search plan:", file=sys.stderr)
                    print(json.dumps(paused["plan"], ensure_ascii=False, indent=2), file=sys.stderr)
                    print("Type 'approve' to continue, or JSON such as {\"action\":\"edit\",\"target\":40}.", file=sys.stderr)
                    print("Plan decision: ", file=sys.stderr, end="", flush=True)
                else:
                    for question in paused["questions"]:
                        print(question, file=sys.stderr)
                    print("Answer: ", file=sys.stderr, end="", flush=True)
                result = graph.invoke(Command(resume=input()), config)
    except (KeyboardInterrupt, EOFError):
        print("\nRun cancelled.", file=sys.stderr)
        return 130
    except httpx.TimeoutException:
        print("The local model timed out while generating a response.", file=sys.stderr)
        return 1
    except (ConnectionError, httpx.ConnectError):
        print("Start Ollama and retry the request.", file=sys.stderr)
        return 1
    except OllamaResponseError as error:
        if error.status_code == 404:
            print("Pull the configured Ollama model. The default is ollama pull qwen3:4b.", file=sys.stderr)
        else:
            print(f"Ollama could not run the model (HTTP {error.status_code}).", file=sys.stderr)
        return 1
    except OpenAIError as error:
        if getattr(error, "code", None) in {"credit_balance_exhausted", "insufficient_quota"}:
            print("The OpenAI API project has no available credits. You can run with --ai-provider ollama.", file=sys.stderr)
        else:
            print(f"Model request failed ({type(error).__name__}). Check the model and connection.", file=sys.stderr)
        return 1
    except MalformedStructuredOutputError as error:
        print(str(error), file=sys.stderr)
        return 1
    except (ValidationError, OutputParserException):
        print("The model returned an invalid response. Try the run again.", file=sys.stderr)
        return 1
    except GraphRecursionError:
        print("The run reached its step limit. Start a new run with a more specific request.", file=sys.stderr)
        return 1
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 1
    finally:
        if store is not None:
            store.conn.close()

    brief = MarketBrief.model_validate(result["brief"])
    markdown = render_markdown(brief)
    brief_json = brief.model_dump_json(indent=2)
    if args.output_dir:
        try:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "brief.json").write_text(brief_json + "\n", encoding="utf-8")
            (args.output_dir / "brief.md").write_text(markdown, encoding="utf-8")
        except OSError as error:
            print(f"Could not save the brief files: {error}", file=sys.stderr)
            return 1
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.brief_json:
        print(brief_json)
    else:
        print(markdown, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
