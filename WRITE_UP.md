# Talent Market Scout — Technical Write-Up

## Architecture

Talent Market Scout is a Python LangGraph `StateGraph` with a typed `ScoutState`. It assesses a hiring request, asks for missing details when needed, proposes a bounded job-search plan, retrieves public postings through a LangChain `@tool`, analyzes evidence, and produces one Pydantic-validated brief in JSON and Markdown. The model selects allowed titles and pages; application code deduplicates postings, computes counts and salary statistics, and checks narrative numbers against those facts. LangGraph `Send` fans out skill-analysis batches in parallel. The web dashboard presents the findings with source links and charts.

## Human-in-the-loop

There are two pauses. For an unclear request, `interrupt()` asks focused questions; `Command(resume=...)` continues the same checkpointed thread and re-assesses the answer. After planning, a second `interrupt()` lets the user approve or edit titles, location, date range, work mode, and target before any fetch. Both flows are available in the CLI and web app. A LangGraph Store remembers preferred currency locally; its Vercel in-memory configuration may not persist across function instances or restarts.

## Failure modes and limits

Job feeds can omit roles, return stale or incomplete dates, or disclose little pay. Provider errors are recorded; bounded retries widen the date window, and the brief can still report a small sample. Firecrawl/Hirebase is an optional recent-posting fallback and was disabled during the sample runs to conserve credits. Gemini's free-tier per-minute request limit stopped seven of the ten local validation pairs with HTTP 429. Three pairs completed: 14 postings in total, with no disclosed pay. The samples show one clear run and one clarified run. These counts describe retrieved postings, not all vacancies or candidate supply; hiring outlook is a directional proxy.

## What's next

Repeat the broader live validation when model quota is available, improve posting coverage by city and role, and monitor provider freshness. For production, replace the Vercel in-memory preference Store with durable storage and add usage controls before sharing the public app.
