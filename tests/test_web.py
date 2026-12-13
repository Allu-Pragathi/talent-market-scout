import os
import unittest
from unittest.mock import patch

from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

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
    def test_clarification_survives_a_separate_http_request(self):
        config = {"VERCEL": "1", "SCOUT_WEB_SECRET": Fernet.generate_key().decode(), "SCOUT_ACCESS_CODE": ""}
        with patch.dict(os.environ, config), patch.object(web, "web_model", lambda key: ScriptedModel()), \
                patch.object(web, "JobsClient", FixtureJobs), TestClient(web.app) as client:
            self.assertEqual(client.get("/").status_code, 200)
            clear = client.post("/api/run", json={"text": "Data Analyst, Bangalore", "gemini_key": "fixture"})
            self.assertEqual(clear.status_code, 200, clear.text)
            self.assertEqual(clear.json()["brief"]["demand"]["posting_count"], 1)

            paused = client.post("/api/run", json={"text": "Engineer, Karnataka", "gemini_key": "fixture"})
            self.assertEqual(paused.status_code, 200, paused.text)
            self.assertEqual(paused.json()["status"], "clarification")
            answer = "Software Engineer in Bangalore"
            resumed = client.post("/api/run", json={
                "text": answer, "gemini_key": "fixture", "resume_token": paused.json()["resume_token"],
            })
            self.assertEqual(resumed.status_code, 200, resumed.text)
            brief = resumed.json()["brief"]
            self.assertEqual(brief["run_notes"]["clarification"][0]["answer"], answer)
            self.assertEqual(brief["demand"]["posting_count"], 1)

            invalid = client.post("/api/run", json={"text": answer, "gemini_key": "fixture", "resume_token": "invalid"})
            self.assertEqual(invalid.status_code, 400)
