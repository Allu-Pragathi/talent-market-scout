import os
import unittest
from unittest.mock import patch

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import RunnableLambda

import app as web
from scout.jobs import JobsClient
from test_graph import ScriptedModel


class FixtureJobs(JobsClient):
    def search(self, plan, title, page):
        return [{
            "id": "fixture", "title": title, "employer": "Example employer", "location": "Bangalore",
            "url": "https://example.com/posting", "description": "", "posted_date": plan["end_date"],
            "salary_min": None, "salary_max": None, "salary_currency": None, "salary_period": None,
            "salary_is_predicted": None, "source": "fixture",
        }]


class WebTests(unittest.TestCase):
    def test_malformed_model_output_returns_clear_error_after_one_retry(self):
        calls = []

        class MalformedModel:
            def with_structured_output(self, _schema):
                def malformed(_messages):
                    calls.append(1)
                    raise OutputParserException("invalid generated data")
                return RunnableLambda(malformed)

        config = {"VERCEL": "1", "SCOUT_WEB_SECRET": Fernet.generate_key().decode(), "GEMINI_API_KEY": "fixture"}
        with patch.dict(os.environ, config), patch.object(web, "web_model", lambda key: MalformedModel()), \
                patch.object(web, "JobsClient", FixtureJobs), TestClient(web.app) as client:
            response = client.post("/api/run", json={"text": "Data Analyst, Bangalore"})
        self.assertEqual(response.status_code, 502)
        self.assertIn("after one retry", response.json()["detail"])
        self.assertEqual(len(calls), 2)

    def test_clarification_survives_a_separate_http_request(self):
        config = {"VERCEL": "1", "SCOUT_WEB_SECRET": Fernet.generate_key().decode(), "GEMINI_API_KEY": "fixture"}
        client_id = "web-test-user"
        with patch.dict(os.environ, config), patch.object(web, "web_model", lambda key: ScriptedModel()), \
                patch.object(web, "JobsClient", FixtureJobs), TestClient(web.app) as client:
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn("adzuna-attribution", home.text)
            for feature in ("Hiring outlook", "What to do next", "Skills appearing in postings",
                            "Employers hiring for this role", "Pay disclosure", "Posting age",
                            "Annual salary range", "confidence", "Run notes and methodology",
                            "themeToggle", "prefers-color-scheme:dark"):
                self.assertIn(feature, home.text)
            self.assertIn("textContent", home.text)
            self.assertNotIn("innerHTML", home.text)
            clear = client.post("/api/run", json={"text": "Data Analyst, Bangalore", "client_id": client_id})
            self.assertEqual(clear.status_code, 200, clear.text)
            self.assertEqual(clear.json()["status"], "plan_approval")
            self.assertEqual(clear.json()["plan"]["location"], "Bangalore")
            approved = client.post("/api/run", json={
                "text": "approve", "resume_token": clear.json()["resume_token"], "client_id": client_id,
            })
            self.assertEqual(approved.status_code, 200, approved.text)
            self.assertEqual(approved.json()["brief"]["demand"]["posting_count"], 1)

            paused = client.post("/api/run", json={"text": "Engineer, Karnataka", "client_id": client_id})
            self.assertEqual(paused.status_code, 200, paused.text)
            self.assertEqual(paused.json()["status"], "clarification")
            answer = "Software Engineer in Bangalore"
            resumed = client.post("/api/run", json={
                "text": answer, "resume_token": paused.json()["resume_token"], "client_id": client_id,
            })
            self.assertEqual(resumed.status_code, 200, resumed.text)
            self.assertEqual(resumed.json()["status"], "plan_approval")
            edited = client.post("/api/run", json={
                "text": '{"action":"edit","target":40}',
                "resume_token": resumed.json()["resume_token"], "client_id": client_id,
            })
            self.assertEqual(edited.status_code, 200, edited.text)
            brief = edited.json()["brief"]
            self.assertEqual(brief["run_notes"]["clarification"][0]["answer"], answer)
            self.assertEqual(brief["demand"]["posting_count"], 1)
            self.assertEqual(brief["run_notes"]["search_attempts"][0]["plan"]["target"], 40)

            invalid = client.post("/api/run", json={"text": answer, "resume_token": "invalid", "client_id": client_id})
            self.assertEqual(invalid.status_code, 400)
