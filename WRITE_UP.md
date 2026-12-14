# Talent Market Scout — Technical Write-Up

## Architecture

Talent Market Scout is a Python LangGraph `StateGraph` that turns a hiring request into a source-linked JSON and Markdown brief. It assesses the request, proposes a bounded search plan, retrieves real job postings through provider APIs, and analyzes the result. Application code normalizes employer names, filters postings outside the requested geography, removes same-title/employer/location reposts, computes demand, recency, salary and skill coverage, and checks narrative numbers against those facts. LangGraph `Send` fans out skill-analysis batches in parallel. A responsive dashboard presents the findings and links evidence cards to source postings.

Hiring outlook is an employer-side proxy. A non-provisional rating needs at least 10 postings dated within 30 days. Favourable requires 10–19 recent postings across at most 7 identifiable employers. Hard to fill retains the existing thresholds of 30 total postings, 5 employers, 15 recent-30-day postings, and 5 recent-7-day postings. Older postings alone cannot produce Favourable. Fewer than five comparable salaries means showing only observed annualized midpoints. Generic skills such as coding and testing are removed; coverage below 20% is directional. If AI narrative generation fails after one retry, computed template text preserves the findings.

## Human-in-the-loop

There are two LangGraph interrupts. An unclear request pauses for clarification and resumes on the same thread. Once the intent is clear, the proposed titles, location, dates, and target are shown for approval or edits before any provider fetch. Both pauses work in the CLI and web app. A LangGraph Store remembers a preferred currency locally; the Vercel in-memory Store may not persist across function instances or restarts.

## Validation and honest failure modes

On 2026-12-14, all 41 test cases were exercised across a full-suite run and a network-enabled rerun of the graph tests. The network-enabled graph run passed 19 of 20 tests: the live Adzuna search found 20 Bangalore/Bengaluru Data Analyst matches on page one, and Himalayas returned 4 postings for the clear request and 17 after pause/resume. Youth4work returned zero postings without a provider error, so its test failed before reaching pause/resume. These live checks used a scripted model and did not call Gemini. A separate full-suite run in the restricted network environment could not reach the providers.

Two full local Gemini + Adzuna CLI runs used `--provider adzuna --target 12`. `Data Analyst, Bangalore` returned 11 in-scope postings, all dated within 30 days, from 11 identifiable employers; none disclosed pay. The clarified `Engineer, Karnataka` → `Software Engineer in Bangalore` run returned 6 in-scope postings, all dated within 30 days, 3 within 7 days, no disclosed pay, and removed 1 repost. The second result has thin evidence and a provisional outlook. The first is adequate for demand counts but weak for compensation. These runs are in local ignored `runs/final-sample-clear/` and `runs/final-sample-clarified/`; the tracked older sample briefs were left unchanged because the new outputs were weak.

Job feeds can return incomplete, stale, or geographically ambiguous listings; pay disclosure and posting descriptions are sparse. A recent provider-reported date does not prove that a vacancy remains open. Provider/model limits can interrupt runs, and counts describe only retrieved samples—not total vacancies or candidate supply. Firecrawl/Hirebase fallback was disabled for these sample runs.

## What's next

Improve relevant posting coverage and pay disclosure, then regenerate submission samples only when real runs provide sufficiently strong evidence. For production, replace Vercel's in-memory preference Store with durable storage and keep provider usage bounded and monitored.
