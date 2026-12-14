# Talent Market Scout — Technical Write-Up

## Architecture

The Python LangGraph `StateGraph` turns hiring requests into source-linked JSON and Markdown briefs. It assesses requests, proposes bounded search plans, fetches real postings, and computes demand, recency, pay, and skill coverage after normalizing employers, removing reposts, and filtering geography. AI claims are checked against computed facts; LangGraph `Send` analyzes skill batches in parallel. The responsive dashboard links findings to source postings.

Hiring outlook is an employer-side proxy. A non-provisional rating requires at least 10 postings dated within 30 days. Favourable requires 10–19 recent postings across at most 7 identifiable employers; Hard to fill requires at least 30 total postings, 5 employers, 15 postings within 30 days, and 5 within 7 days. Older postings alone cannot produce Favourable. With fewer than five comparable salaries, the brief shows observed values without median or quartiles. Generic skills such as coding and testing are filtered, and skills with less than 20% posting coverage are directional. If AI narrative generation fails after one retry, computed template text preserves the findings.

## Human-in-the-loop

An unclear request pauses for clarification and resumes on the same thread. The proposed titles, location, dates, and target can then be approved or edited before fetches begin. Both interrupts work in the CLI and web app. A LangGraph Store remembers currency locally; Vercel's in-memory Store may not persist across function instances or restarts.

## Validation and limitations

On 2026-12-14, real Adzuna CLI runs used `--provider adzuna --target 12` with Gemini `gemini-3.1-flash-lite`. `Data Analyst, Bangalore` returned 11 in-scope postings from 11 identifiable employers; all were dated within 30 days, none disclosed pay, and one repost was removed. `Engineer, Karnataka` prompted: “Could you please specify the engineering specialty (e.g., Software, Civil, Mechanical)?” After the answer “Software Engineer in Bangalore,” the resumed run returned 6 postings from 6 employers; all were dated within 30 days, 3 within 7 days, none disclosed pay, and one repost was removed. The clarified sample is below the target of 12. Both samples are weak for compensation and do not estimate total market supply.

The live Adzuna check found 20 Bangalore/Bengaluru Data Analyst matches on page one. Himalayas returned 4 postings for a clear request and 17 after pause/resume. The live Youth4work test failed because its clear search returned zero postings without a provider error; the pause/resume path was not reached. Live graph checks used a scripted model and did not call Gemini. A full-suite run in the restricted network environment could not reach external job APIs; the graph tests were rerun with network access. Feeds may be incomplete, stale, or geographically ambiguous, and a reported posting date does not prove a job is still open. Firecrawl/Hirebase fallback was disabled for the two sample runs.

## What's next

Improve posting coverage and pay disclosure. For production, use durable storage for currency preferences and keep provider usage bounded and monitored.
