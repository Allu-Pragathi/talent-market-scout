# Talent Market Scout — technical write-up

## Architecture

The agent is a Python LangGraph `StateGraph` with a typed `ScoutState`. Its nodes assess the request, clarify ambiguity, plan a search, fetch postings, optionally retry, add a recent-posting fallback, and write the brief. Conditional graph edges decide whether to ask questions and whether to broaden the search. A LangChain `@tool` wraps the public jobs API call, and the model selects allowed title/page searches. Pydantic models validate intake, skill extraction, findings, and the final brief. The search evidence and analysis calculations stay in application code so counts and pay statistics are traceable to posting IDs.

## Human-in-the-loop

The `clarify` node uses LangGraph `interrupt()` to pause with one to three focused questions. The application persists a checkpoint under the run's thread ID and resumes with `Command(resume=answer)`, then re-assesses the request with the answer included. Clear requests skip the pause. A sample of each path is in `samples/`.

## Failure modes and limitations

Public job feeds can be incomplete, stale, rate-limited, or inconsistent about dates, titles, locations, and compensation. Search scope and title filters can omit relevant jobs. The graph retries with broader date windows and title variants up to two times, deduplicates results, records provider errors, and continues with a small sample when necessary. The seven-day Firecrawl/Hirebase fallback is optional and can fail when its account has no access or credits. Brief counts describe retrieved postings, not total vacancies or candidate supply. Salary recommendations are omitted when there is not enough comparable disclosed pay. Skill extraction is LLM-assisted and checked against posting text, but it can still miss skills or alias variants.

## What I would build next

I would add more authorized employer/ATS feeds, monitor provider freshness and coverage by city, and maintain a small benchmark of role/location queries with known expected results. I would also add persisted production checkpoints beyond the current deployment's SQLite-backed configuration, stronger observability for provider failures, and a short browser-recorded walkthrough showing both the direct and pause/resume flows.
