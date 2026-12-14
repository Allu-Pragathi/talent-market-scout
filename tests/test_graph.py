import json
import os
import re
import unittest
import threading
import time
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import httpx
from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout.brief import BriefNarrative, ExtractedSkills, NarrativeInsight, SkillBatch
from scout.graph import MAX_SEARCH_CALLS, MAX_TARGET_POSTINGS, TARGET_POSTINGS, build_graph
from scout.jobs import JobsClient
from scout.state import HiringRequest, IntakeAssessment, TitleVariants


class ScriptedModel:
    """Returns predictable model responses without replacing LangGraph or its tool."""

    def with_structured_output(self, schema):
        if schema is SkillBatch:
            return RunnableLambda(lambda _: SkillBatch(postings=[]))
        if schema is BriefNarrative:
            def write_narrative(messages):
                payload = json.loads(messages[-1][1])
                facts = payload["facts"]
                return BriefNarrative(
                    summary=[fact["statement"] for fact in facts[:2]],
                    insights=[NarrativeInsight(fact_id=fact["id"], statement=fact["statement"]) for fact in facts],
                    suggested_title=payload["title_candidates"][0],
                )
            return RunnableLambda(write_narrative)
        if schema is IntakeAssessment:
            return RunnableLambda(self.assess)
        if schema is TitleVariants:
            return RunnableLambda(lambda _: TitleVariants(titles=[]))
        raise AssertionError(f"Unexpected output schema: {schema}")

    def assess(self, messages):
        payload = json.loads(messages[-1][1])
        if payload["request"].startswith("Data Analyst, Bangalore"):
            return IntakeAssessment(request=HiringRequest(
                role="Data Analyst", location="Bangalore", country_code="IN",
                currency="USD" if "USD" in payload["request"] else None,
            ))
        if payload["request"] == "Engineer, Karnataka":
            if payload["clarifications"] and "Software Engineer" in payload["clarifications"][-1]["answer"]:
                return IntakeAssessment(request=HiringRequest(
                    role="Software Engineer", location="Bangalore", country_code="IN",
                ))
            return IntakeAssessment(questions=["What kind of engineer, and which city in Karnataka?"])
        if payload["request"] == "Engineer, Texas":
            if payload["clarifications"] and "Software Engineer" in payload["clarifications"][-1]["answer"]:
                return IntakeAssessment(request=HiringRequest(
                    role="Software Engineer", location="Austin, Texas", country_code="US",
                ))
            return IntakeAssessment(questions=["What kind of engineer, and which city in Texas?"])
        raise AssertionError(f"Unexpected request: {payload['request']}")

    def bind_tools(self, tools):
        self.tool = tools[0]

        def pick_search(messages):
            plan = json.loads(messages[-1][1])
            pages = [plan["max_page"]]
            if plan["max_calls"] == 2 and "Youth4work" in plan["scope"]:
                pages = [1, plan["max_page"]]
            return AIMessage(content="", tool_calls=[{
                "name": self.tool.name,
                "args": {"title": plan["allowed_titles"][0], "page": page},
                "id": f"search-{page}",
            } for page in pages])

        return RunnableLambda(pick_search)


def config(thread_id, user_id="local-test-user"):
    return {"configurable": {"thread_id": thread_id, "user_id": user_id}}


def example_posting(title, slug):
    return {
        "title": title,
        "companyName": "Fixture company",
        "applicationLink": f"https://example.com/jobs/{slug}?utm_source=api",
        "guid": slug,
        "locationRestrictions": [],
        "pubDate": 1796256000,
        "salaryPeriod": "annual",
        "currency": "USD",
    }


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.status = 200
        self.http = httpx.Client(transport=httpx.MockTransport(self.respond))
        self.addCleanup(self.http.close)
        self.graph = build_graph(ScriptedModel(), JobsClient(self.http, "himalayas"), today=date(2026, 12, 12),
                                 target=12, require_plan_approval=False)

    def test_default_target_and_page_search_budget_are_bounded(self):
        self.assertEqual(TARGET_POSTINGS, 50)
        self.assertEqual(MAX_TARGET_POSTINGS, 60)
        self.assertEqual(MAX_SEARCH_CALLS, 3)
        with self.assertRaisesRegex(ValueError, "between 1 and 60"):
            build_graph(ScriptedModel(), JobsClient(self.http, "himalayas"), target=61)

    def test_search_plan_interrupt_can_be_edited_before_any_fetch(self):
        graph = build_graph(ScriptedModel(), JobsClient(self.http, "himalayas"), today=date(2026, 12, 12), target=12)
        thread = config("plan-edit")
        paused = graph.invoke({"original_request": "Data Analyst, Bangalore"}, thread)
        self.assertEqual(paused["__interrupt__"][0].value["kind"], "plan_approval")
        self.assertEqual(self.requests, [])

        result = graph.invoke(Command(resume=json.dumps({
            "action": "edit", "location": "Austin, Texas", "country_code": "US", "target": 1,
        })), thread)
        self.assertFalse(result.get("__interrupt__"))
        self.assertEqual(result["plan"]["location"], "Austin, Texas")
        self.assertEqual(result["plan"]["target"], 1)
        self.assertEqual(result["request"]["country_code"], "US")
        self.assertEqual({url.params["country"] for url in self.requests}, {"US"})
        self.assertIn("edited the search plan", " ".join(result["notes"]))

    def test_langgraph_store_remembers_currency_by_user_across_threads(self):
        store = InMemoryStore()
        for request, thread, user, expected_source in [
            ("Data Analyst, Bangalore USD", "currency-set", "user-1", "request"),
            ("Data Analyst, Bangalore", "currency-remembered", "user-1", "store"),
            ("Data Analyst, Bangalore", "currency-isolated", "user-2", None),
        ]:
            graph = build_graph(ScriptedModel(), JobsClient(self.http, "himalayas"), today=date(2026, 12, 12),
                                target=12, require_plan_approval=False, store=store)
            result = graph.invoke({"original_request": request}, config(thread, user))
            self.assertEqual(result.get("currency_preference_source"), expected_source)
            if thread == "currency-remembered":
                self.assertEqual(result["brief"]["compensation"]["currency"], "USD")
                self.assertTrue(any("filled from the user's LangGraph Store preference" in item
                                    for item in result["brief"]["run_notes"]["assumptions"]))
            if thread == "currency-isolated":
                self.assertIsNone(result["brief"]["compensation"]["currency"])

    def test_send_runs_skill_batches_in_parallel_and_merges_results(self):
        class ManyJobs(JobsClient):
            def search(self, plan, title, page):
                return [{
                    "id": f"many:{index}", "title": f"Senior Data Analyst {index}", "employer": f"Employer {index % 7}",
                    "url": f"https://example.com/jobs/{index}", "location": "Bangalore",
                    "description": "Python and SQL", "posted_date": "2026-12-10", "salary_min": None,
                    "salary_max": None, "salary_currency": None, "salary_period": None,
                    "salary_is_predicted": None, "source": "fixture",
                } for index in range(27)]

        class ParallelModel(ScriptedModel):
            def __init__(self):
                super().__init__()
                self.lock = threading.Lock()
                self.active = 0
                self.max_active = 0

            def with_structured_output(self, schema):
                if schema is not SkillBatch:
                    return super().with_structured_output(schema)
                return RunnableLambda(self.extract_batch)

            def extract_batch(self, messages):
                payload = json.loads(messages[-1][1])
                with self.lock:
                    self.active += 1
                    self.max_active = max(self.max_active, self.active)
                time.sleep(0.08)
                with self.lock:
                    self.active -= 1
                return SkillBatch(postings=[ExtractedSkills(row=item["row"], skills=["Python", "SQL"])
                                            for item in payload])

        model = ParallelModel()
        graph = build_graph(model, ManyJobs(self.http, "himalayas"), today=date(2026, 12, 12), target=50,
                            require_plan_approval=False)
        result = graph.invoke({"original_request": "Data Analyst, Bangalore"}, config("send-batches"))
        brief = result["brief"]
        self.assertEqual(brief["run_notes"]["analysis_batches"], 2)
        self.assertEqual(brief["run_notes"]["skill_postings_analyzed"], 27)
        self.assertGreaterEqual(model.max_active, 2)
        self.assertEqual({item["name"]: item["posting_count"] for item in brief["skills"]},
                         {"Python": 27, "SQL": 27})

    def test_large_provider_page_is_capped_at_requested_target(self):
        class ManyJobs(JobsClient):
            def search(self, plan, title, page):
                return [{
                    "id": f"many:{index}", "title": "Data Analyst", "employer": f"Employer {index % 7}",
                    "url": f"https://example.com/jobs/{index}", "location": "Bangalore", "description": "",
                    "posted_date": "2026-12-10", "salary_min": None, "salary_max": None,
                    "salary_currency": None, "salary_period": None, "salary_is_predicted": None,
                    "source": "fixture",
                } for index in range(100)]

        graph = build_graph(ScriptedModel(), ManyJobs(self.http, "himalayas"), today=date(2026, 12, 12), target=50,
                            require_plan_approval=False)
        result = graph.invoke({"original_request": "Data Analyst, Bangalore"}, config("cap-target"))
        self.assertEqual(len(result["postings"]), 50)
        self.assertEqual(result["plan"]["target"], 50)

    def test_large_target_stops_after_three_search_calls(self):
        class EmptyJobs(JobsClient):
            def search(self, plan, title, page):
                return []

        graph = build_graph(ScriptedModel(), EmptyJobs(self.http, "himalayas"), today=date(2026, 12, 12), target=50,
                            require_plan_approval=False)
        result = graph.invoke({"original_request": "Data Analyst, Bangalore"}, config("call-budget"))
        queries = [query for attempt in result["attempts"] for query in attempt["queries"]]
        self.assertEqual(len(queries), MAX_SEARCH_CALLS)
        self.assertLess(len(result["postings"]), 50)

    def respond(self, request):
        self.requests.append(request.url)
        if self.status != 200:
            return httpx.Response(self.status, json={})
        return httpx.Response(200, json={"jobs": [
            example_posting("Senior Data Analyst", "analyst"),
            example_posting("Senior Data Analyst", "analyst"),
            example_posting("Software Engineer", "engineer"),
        ]})

    def test_clear_request_searches_without_interrupt_and_stops_after_two_retries(self):
        result = self.graph.invoke({"original_request": "Data Analyst, Bangalore"}, config("clear"))
        self.assertFalse(result.get("__interrupt__"))
        self.assertEqual(len(result["postings"]), 1)
        self.assertEqual(result["postings"][0]["title"], "Senior Data Analyst")
        self.assertEqual([attempt["new_postings"] for attempt in result["attempts"]], [1, 0, 0])
        self.assertEqual([url.params["page"] for url in self.requests], ["1", "2"])
        self.assertEqual({url.params["country"] for url in self.requests}, {"IN"})

    def test_ambiguous_request_pauses_again_for_vague_answer_and_resumes_same_thread(self):
        thread = config("ambiguous")
        paused = self.graph.invoke({"original_request": "Engineer, Texas"}, thread)
        self.assertTrue(paused["__interrupt__"][0].value["questions"])
        self.assertEqual(self.graph.get_state(thread).next, ("clarify",))
        self.assertEqual(self.requests, [])
        paused_again = self.graph.invoke(Command(resume="Any engineer"), thread)
        self.assertTrue(paused_again["__interrupt__"])
        self.assertEqual(self.requests, [])

        answer = "Software Engineer in Austin, Texas"
        result = self.graph.invoke(Command(resume=answer), thread)
        self.assertFalse(result.get("__interrupt__"))
        self.assertEqual(self.graph.get_state(thread).next, ())
        self.assertEqual([item["answer"] for item in result["clarifications"]], ["Any engineer", answer])
        self.assertEqual(result["postings"][0]["title"], "Software Engineer")
        self.assertEqual({url.params["country"] for url in self.requests}, {"US"})

    def test_rate_limit_is_reported_and_search_stops(self):
        self.status = 429
        result = self.graph.invoke({"original_request": "Data Analyst, Bangalore"}, config("rate-limit"))
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(result["postings"], [])
        self.assertIn("HTTP 429", result["attempts"][0]["errors"][0])
        self.assertEqual(result["brief"]["demand"]["posting_count"], 0)

    def test_server_error_still_produces_a_brief(self):
        self.status = 503
        result = self.graph.invoke({"original_request": "Data Analyst, Bangalore"}, config("server-error"))
        self.assertEqual(len(result["attempts"]), 3)
        self.assertTrue(all("HTTP 503" in item["errors"][0] for item in result["attempts"]))
        self.assertIsNone(result["brief"]["compensation"]["median"])

    def test_jobs_api_timeout_still_produces_a_brief(self):
        def timeout(request):
            raise httpx.ReadTimeout("fixture timeout", request=request)

        with httpx.Client(transport=httpx.MockTransport(timeout)) as http:
            graph = build_graph(ScriptedModel(), JobsClient(http, "himalayas"), require_plan_approval=False)
            result = graph.invoke({"original_request": "Data Analyst, Bangalore"}, config("timeout"))
        self.assertEqual(len(result["attempts"]), 3)
        self.assertTrue(all("timed out" in item["errors"][0] for item in result["attempts"]))
        self.assertEqual(result["brief"]["run_notes"]["postings_analyzed"], 0)

    def test_firecrawl_adds_only_dated_city_matches_when_primary_results_are_old(self):
        def respond(request):
            if request.url.host == "mcp.youth4work.com":
                return httpx.Response(200, json={"results": [{
                    "id": 1, "title": "Data Analyst", "company": "Primary Employer", "city": "Bangalore",
                    "posted": "2026-11-09", "url": "https://example.com/old",
                }]})
            self.assertEqual(str(request.url), "https://api.firecrawl.dev/v2/scrape")
            self.assertEqual(request.headers["Authorization"], "Bearer fixture-key")
            options = json.loads(request.content)["alexandria"]["options"]
            self.assertEqual(options["geo_locations"], [{"city": "Bangalore", "country": "India"}])
            self.assertEqual((options["date_posted_from"], options["date_posted_to"]), ("2026-12-07", "2026-12-13"))
            row = {
                "_id": "one", "job_title": "Data Analyst", "company_name": "Recent Employer",
                "date_posted": "2026-12-07", "application_link": "https://example.com/recent",
                "locations": [{"city": "Bengaluru", "country": "India"}],
            }
            return httpx.Response(200, json={"success": True, "data": {"alexandria": [{"data": {"jobs": [
                row, {**row, "_id": "duplicate", "application_link": "https://example.com/recent?tracking=yes"},
                {**row, "_id": "too-old", "date_posted": "2026-12-06"},
                {**row, "_id": "wrong-city", "locations": [{"city": "Pune", "country": "India"}]},
                {**row, "_id": "wrong-role", "job_title": "Senior Data Engineer"},
                {**row, "_id": "related-role", "job_title": "Senior Analyst, EDT Data Operations",
                 "company_name": "Different Employer", "application_link": "https://example.com/data-operations"},
            ]}}]}})

        with httpx.Client(transport=httpx.MockTransport(respond)) as http:
            graph = build_graph(ScriptedModel(), JobsClient(http, "youth4work"), today=date(2026, 12, 13),
                                firecrawl_key="fixture-key", require_plan_approval=False)
            result = graph.invoke({"original_request": "Data Analyst, Bangalore"}, config("recent-fallback"))
        self.assertEqual({posting["source"] for posting in result["postings"]}, {"youth4work", "firecrawl:hirebase"})
        self.assertEqual(result["brief"]["demand"]["posted_in_last_7_days"], 1)
        self.assertEqual(result["brief"]["demand"]["posting_count"], 2)

    def test_adzuna_passes_city_and_preserves_salary_flag(self):
        def respond(request):
            self.assertEqual(request.url.path, "/v1/api/jobs/in/search/1")
            self.assertEqual(request.url.params["where"], "Bangalore")
            self.assertEqual(request.url.params["max_days_old"], "30")
            return httpx.Response(200, json={"results": [{
                "id": "42", "title": "Data Analyst", "redirect_url": "https://example.com/jobs/42",
                "location": {"display_name": "Bangalore"}, "created": "2026-12-10T00:00:00Z",
                "salary_min": 500000, "salary_max": 600000, "salary_is_predicted": 1,
            }]})

        with patch.dict(os.environ, {"ADZUNA_APP_ID": "test-id", "ADZUNA_APP_KEY": "test-key"}):
            with httpx.Client(transport=httpx.MockTransport(respond)) as http:
                jobs = JobsClient(http, "adzuna")
                result = jobs.search({
                    "location": "Bangalore", "country_code": "IN", "titles": ["data analyst"],
                    "start_date": "2026-11-12", "end_date": "2026-12-12", "target": 12,
                }, "data analyst", 1)
        self.assertEqual(result[0]["salary_currency"], "INR")
        self.assertEqual(result[0]["salary_period"], "annual")
        self.assertTrue(result[0]["salary_is_predicted"])

    def test_jobicy_us_remote_search_uses_the_requested_country_for_eligibility(self):
        def respond(request):
            self.assertEqual(request.url.params["geo"], "anywhere")
            return httpx.Response(200, json={"jobs": [{
                "id": 1, "jobTitle": "Remote Data Analyst", "companyName": "Example",
                "jobGeo": "Worldwide", "url": "https://example.com/remote-analyst",
                "pubDate": "2026-12-10",
            }]})

        with httpx.Client(transport=httpx.MockTransport(respond)) as http:
            results = JobsClient(http, "jobicy").search({
                "location": "United States", "country_code": "US", "work_mode": "remote",
                "titles": ["remote data analyst"], "start_date": "2026-11-12",
                "end_date": "2026-12-12", "target": 12,
            }, "remote data analyst", 1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["source"], "jobicy")

    def test_multi_adzuna_covers_us_city_and_remote_searches_when_configured(self):
        with patch.dict(os.environ, {"ADZUNA_APP_ID": "test-id", "ADZUNA_APP_KEY": "test-key"}):
            client = JobsClient(httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"results": []}))), "multi")
            self.addCleanup(client.client.close)
            base = {"location": "Austin, Texas", "country_code": "US", "titles": ["analyst"],
                    "start_date": "2026-11-12", "end_date": "2026-12-12", "target": 12}
            city_sources = client._sources({**base, "work_mode": None})
            remote_sources = client._sources({**base, "work_mode": "remote"})
        self.assertIn("adzuna", {source.provider for source in city_sources})
        self.assertIn("adzuna", {source.provider for source in remote_sources})

    def test_adzuna_remote_query_uses_remote_location_and_filters_nonremote_rows(self):
        def respond(request):
            self.assertEqual(request.url.params["where"], "remote")
            return httpx.Response(200, json={"results": [
                {"id": 1, "title": "Remote Analyst", "redirect_url": "https://example.com/remote",
                 "location": {"display_name": "Remote, US"}, "created": "2026-12-10T00:00:00Z"},
                {"id": 2, "title": "Analyst", "redirect_url": "https://example.com/local",
                 "location": {"display_name": "Austin, TX"}, "created": "2026-12-10T00:00:00Z"},
            ]})

        with patch.dict(os.environ, {"ADZUNA_APP_ID": "test-id", "ADZUNA_APP_KEY": "test-key"}):
            with httpx.Client(transport=httpx.MockTransport(respond)) as http:
                results = JobsClient(http, "adzuna").search({
                    "location": "United States", "country_code": "US", "work_mode": "remote",
                    "titles": ["analyst"], "start_date": "2026-11-12", "end_date": "2026-12-12",
                    "target": 12,
                }, "analyst", 1)
        self.assertEqual([posting["id"] for posting in results], ["adzuna:1"])

    def test_youth4work_accepts_the_city_alias_and_excludes_other_locations(self):
        def respond(request):
            self.assertEqual(request.method, "POST")
            self.assertEqual(json.loads(request.content), {"query": "data analyst", "city": "Bangalore", "page": 1})
            sample = {"id": 42, "title": "Data Analyst", "company": "Fixture company", "city": "Bangalore",
                      "posted": "2026-12-10", "url": "https://example.com/jobs/42", "salaryLakhsPerYear": "4.5-6"}
            return httpx.Response(200, json={"results": [sample, {**sample, "id": 43, "city": "Pune"}]})

        with httpx.Client(transport=httpx.MockTransport(respond)) as http:
            results = JobsClient(http, "youth4work").search({
                "location": "Bengaluru, Karnataka", "country_code": "IN", "titles": ["data analyst"],
                "start_date": "2026-11-12", "end_date": "2026-12-12", "target": 12,
            }, "data analyst", 1)
        self.assertEqual([posting["location"] for posting in results], ["Bangalore"])
        self.assertEqual((results[0]["salary_min"], results[0]["salary_max"]), (450_000, 600_000))


@unittest.skipUnless(os.getenv("SCOUT_LIVE_JOBS_TEST") == "1", "live API is opt-in")
class LiveJobsTests(unittest.TestCase):
    def test_both_paths_fetch_real_postings(self):
        requests = []
        with httpx.Client(timeout=18, event_hooks={"response": [lambda response: requests.append(response)]}) as http:
            graph = build_graph(ScriptedModel(), JobsClient(http, "himalayas"), require_plan_approval=False)
            clear = graph.invoke({"original_request": "Data Analyst, Bangalore"}, config("live-clear"))
            self.assertFalse(clear.get("__interrupt__"))
            self.assertTrue(clear["postings"], clear["attempts"])
            self.assertTrue(all(posting["source"] == "himalayas" for posting in clear["postings"]))

            thread = config("live-ambiguous")
            before_pause = len(requests)
            paused = graph.invoke({"original_request": "Engineer, Texas"}, thread)
            self.assertTrue(paused["__interrupt__"])
            self.assertEqual(len(requests), before_pause)
            resumed = graph.invoke(Command(resume="Software Engineer in Austin, Texas"), thread)
            self.assertFalse(resumed.get("__interrupt__"))
            self.assertTrue(resumed["postings"], resumed["attempts"])
            self.assertEqual(resumed["request"]["location"], "Austin, Texas")
            self.assertTrue(all(response.status_code == 200 for response in requests))
            print(f"Live clear run: {len(clear['postings'])} unique postings.")
            print(f"Live pause/resume run: {len(resumed['postings'])} unique postings.")


@unittest.skipUnless(os.getenv("SCOUT_LIVE_ADZUNA_TEST") == "1", "live Adzuna API is opt-in")
class AdzunaLiveTests(unittest.TestCase):
    def test_bangalore_search_returns_a_city_match(self):
        load_dotenv(Path(__file__).resolve().parent.parent / ".env")
        today = date.today()
        with httpx.Client(timeout=18) as http:
            results = JobsClient(http, "adzuna").search({
                "titles": ["data analyst"], "location": "Bangalore", "country_code": "IN",
                "start_date": (today - timedelta(days=30)).isoformat(), "end_date": today.isoformat(),
                "target": 12,
            }, "data analyst", 1)
        matches = [posting for posting in results if (
            re.search(r"\b(?:bangalore|bengaluru)\b", posting["location"], re.IGNORECASE)
            and {"data", "analyst"} <= set(re.findall(r"\w+", posting["title"].casefold()))
        )]
        self.assertTrue(matches, f"No city-confirmed Data Analyst titles among {len(results)} postings on page one.")
        print(f"Found {len(matches)} Data Analyst postings with a Bangalore/Bengaluru location on page one.")


@unittest.skipUnless(os.getenv("SCOUT_LIVE_YOUTH4WORK_TEST") == "1", "live Youth4work API is opt-in")
class Youth4workLiveTests(unittest.TestCase):
    def test_bangalore_clear_and_clarified_requests(self):
        with httpx.Client(timeout=18) as http:
            graph = build_graph(ScriptedModel(), JobsClient(http, "youth4work"), require_plan_approval=False)
            clear = graph.invoke({"original_request": "Data Analyst, Bangalore"}, config("india-clear"))
            self.assertFalse(clear.get("__interrupt__"))
            self.assertTrue(clear["postings"], clear["attempts"])

            thread = config("india-ambiguous")
            paused = graph.invoke({"original_request": "Engineer, Karnataka"}, thread)
            self.assertTrue(paused["__interrupt__"])
            resumed = graph.invoke(Command(resume="Software Engineer in Bangalore"), thread)
            self.assertFalse(resumed.get("__interrupt__"))
            self.assertTrue(resumed["postings"], resumed["attempts"])
            for label, result in [("Clear run", clear), ("Pause/resume run", resumed)]:
                self.assertEqual({posting["location"].casefold() for posting in result["postings"]}, {"bangalore"})
                print(f"{label}: {len(result['postings'])} unique Bangalore postings.")
