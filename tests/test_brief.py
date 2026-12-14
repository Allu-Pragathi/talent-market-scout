import json
import unittest

import httpx
from langchain_core.runnables import RunnableLambda

from scout.brief import (
    BATCH_SIZE, BriefNarrative, ExtractedSkills, MarketBrief, NarrativeInsight,
    SkillBatch, analyze_market, render_markdown,
)
from scout.structured import MalformedStructuredOutputError


def posting(number, *, description="PostgreSQL and Python", low=None, high=None, period=None, currency=None, predicted=None):
    return {
        "id": f"job-{number}", "title": "Data Analyst", "employer": f"Employer {number % 6}",
        "location": "Bangalore", "url": f"https://example.com/jobs/{number}", "description": description,
        "posted_date": "2026-12-10", "salary_min": low, "salary_max": high, "salary_currency": currency,
        "salary_period": period, "salary_is_predicted": predicted, "source": "fixture",
    }


def state(postings, currency=None):
    return {
        "original_request": "Data Analyst, Bangalore",
        "request": {"role": "Data Analyst", "location": "Bangalore", "country_code": "IN", "currency": currency},
        "plan": {"start_date": "2026-11-12", "end_date": "2026-12-12"},
        "notes": ["Fixture scope"], "postings": postings,
    }


class SkillModel:
    def __init__(self, *, fail_first=False):
        self.batch_sizes = []
        self.fail_first = fail_first

    def with_structured_output(self, schema):
        if schema is SkillBatch:
            return RunnableLambda(self.extract)
        if schema is BriefNarrative:
            return RunnableLambda(self.write_narrative)
        raise AssertionError(f"Unexpected output schema: {schema}")

    @staticmethod
    def write_narrative(messages):
        payload = json.loads(messages[-1][1])
        facts = payload["facts"]
        return BriefNarrative(
            summary=[fact["statement"] for fact in facts[:2]],
            insights=[NarrativeInsight(fact_id=fact["id"], statement=fact["statement"]) for fact in facts],
            suggested_title=payload["title_candidates"][0],
        )

    def extract(self, messages):
        batch = json.loads(messages[-1][1])
        self.batch_sizes.append(len(batch))
        if self.fail_first and len(self.batch_sizes) == 1:
            raise httpx.ReadTimeout("fixture timeout")
        return SkillBatch(postings=[
            ExtractedSkills(row=item["row"], skills=["Postgres", "PostgreSQL", "Python", "Python", "Invented"])
            for item in batch
        ])


class BriefTests(unittest.TestCase):
    def test_adzuna_postings_include_required_country_attribution_in_outputs(self):
        ad = posting(1)
        ad["source"] = "adzuna"
        brief = analyze_market(SkillModel(), state([ad]))
        self.assertEqual(brief.sources[0].attribution_label, "Adzuna")
        self.assertEqual(brief.sources[0].attribution_url, "https://www.adzuna.in")
        self.assertIn("[Adzuna](https://www.adzuna.in)", render_markdown(brief))

    def test_batched_analysis_merges_over_200_postings_and_deduplicates_skills(self):
        model = SkillModel()
        postings = [posting(index, description="Postgres, Python" if index % 2 else "PostgreSQL, Python")
                    for index in range(205)]
        brief = analyze_market(model, state(postings + [postings[0]]))
        self.assertEqual(sum(model.batch_sizes), 205)
        self.assertLessEqual(max(model.batch_sizes), BATCH_SIZE)
        self.assertEqual(brief.run_notes.analysis_batches, 9)
        self.assertEqual(brief.demand.posting_count, 205)
        self.assertEqual(brief.demand.posted_in_last_7_days, 205)
        self.assertEqual({skill.name: skill.posting_count for skill in brief.skills},
                         {"PostgreSQL": 205, "Python": 205})
        self.assertEqual(brief.insights[0].confidence, "High")
        self.assertEqual(len({source.id for source in brief.sources}), 205)

    def test_sparse_market_and_mixed_pay_preserve_disclosure_and_use_one_currency(self):
        postings = [
            posting(1, low=20, high=30, currency="INR", period="hourly"),
            posting(2, low=58000, high=62000, currency="INR", period="annual"),
            posting(3, low=3000, high=4000, currency="USD", period="monthly"),
            posting(4, low=100, high=200, currency="INR"),
            posting(5, low=400, high=600, currency="INR", period="annual", predicted=True),
            posting(6),
            posting(7, low=200, high=100, currency="INR", period="annual"),
        ]
        brief = analyze_market(SkillModel(), state(postings, "INR"))
        self.assertEqual(brief.compensation.disclosed_count, 5)
        self.assertEqual(brief.compensation.disclosure_share, 5 / 7)
        self.assertEqual(brief.compensation.comparable_count, 2)
        self.assertEqual(brief.compensation.currency, "INR")
        self.assertEqual(brief.compensation.median, 56000)
        self.assertEqual(brief.compensation.lower_quartile, 54000)
        self.assertEqual(brief.compensation.upper_quartile, 58000)
        self.assertIsNone(brief.recommendations.salary_band)
        self.assertEqual(brief.insights[0].confidence, "Low")
        self.assertEqual(MarketBrief.model_validate_json(brief.model_dump_json()), brief)
        markdown = render_markdown(brief)
        self.assertIn("INR 56,000.00", markdown)
        self.assertIn("https://example.com/jobs/1", markdown)

    def test_empty_brief_and_failed_skill_batch(self):
        empty = analyze_market(SkillModel(), state([]))
        self.assertIsNone(empty.compensation.disclosure_share)
        self.assertIsNone(empty.compensation.median)
        self.assertEqual(empty.demand.posting_count, 0)
        self.assertTrue(all(item.confidence == "Low" for item in empty.insights))
        brief = analyze_market(SkillModel(fail_first=True), state([posting(i) for i in range(32)]))
        self.assertEqual(brief.demand.posting_count, 32)
        self.assertEqual(brief.run_notes.skill_postings_analyzed, 7)
        self.assertIn("Skills batch 1 could not be analyzed by the model.", brief.run_notes.assumptions)

    def test_generic_skills_are_filtered(self):
        class GenericSkillModel(SkillModel):
            def extract(self, messages):
                batch = json.loads(messages[-1][1])
                self.batch_sizes.append(len(batch))
                return SkillBatch(postings=[ExtractedSkills(
                    row=item["row"], skills=["Decision Making", "Problem Solving", "Python"]
                ) for item in batch])

        brief = analyze_market(GenericSkillModel(), state([posting(1, description="Decision Making, Problem Solving, Python")]))
        self.assertEqual([skill.name for skill in brief.skills], ["Python"])

    def test_narrative_uses_a_posting_title_selected_by_the_model(self):
        class SuggestedTitleModel(SkillModel):
            @staticmethod
            def write_narrative(messages):
                payload = json.loads(messages[-1][1])
                facts = payload["facts"]
                return BriefNarrative(
                    summary=[fact["statement"] for fact in facts[:2]],
                    insights=[NarrativeInsight(fact_id=fact["id"], statement=fact["statement"]) for fact in facts],
                    suggested_title="Senior Data Analyst",
                )

        item = posting(1)
        item["title"] = "Senior Data Analyst"
        brief = analyze_market(SuggestedTitleModel(), state([item]))
        self.assertEqual(brief.recommendations.job_title, "Senior Data Analyst")

    def test_hiring_outlook_proxy_returns_all_ratings_and_marks_thin_evidence(self):
        model = SkillModel()
        recent = [posting(index) for index in range(30)]
        hard_to_fill = analyze_market(model, state(recent))
        self.assertEqual(hard_to_fill.hiring_outlook.rating, "Hard to fill")
        self.assertTrue(hard_to_fill.hiring_outlook.is_proxy)
        self.assertEqual(hard_to_fill.hiring_outlook.evidence_level, "Stronger")

        stale = [posting(index) | {"posted_date": "2026-10-01"} for index in range(20)]
        favourable = analyze_market(model, state(stale))
        self.assertEqual(favourable.hiring_outlook.rating, "Favourable")

        middle = [posting(index) | {"posted_date": "2026-12-05"} for index in range(20)]
        competitive = analyze_market(model, state(middle))
        self.assertEqual(competitive.hiring_outlook.rating, "Competitive")

        thin = analyze_market(model, state([posting(index) for index in range(4)]))
        self.assertEqual(thin.hiring_outlook.rating, "Competitive")
        self.assertEqual(thin.hiring_outlook.evidence_level, "Thin")
        self.assertIn("provisional", thin.hiring_outlook.reason)

    def test_narrative_rejects_unsupported_numbers_after_one_retry(self):
        class UnsupportedNumberModel(SkillModel):
            def __init__(self):
                super().__init__()
                self.narrative_calls = 0

            def with_structured_output(self, schema):
                if schema is not BriefNarrative:
                    return super().with_structured_output(schema)
                return RunnableLambda(self.unsupported)

            def unsupported(self, _messages):
                self.narrative_calls += 1
                return BriefNarrative(
                    summary=["There are 999 postings.", "This summary uses unsupported data."],
                    insights=[NarrativeInsight(fact_id="fact-1", statement="There are 999 postings.")],
                    suggested_title="Data Analyst",
                )

        model = UnsupportedNumberModel()
        with self.assertRaisesRegex(MalformedStructuredOutputError, "brief narrative after one retry"):
            analyze_market(model, state([posting(1)]))
        self.assertEqual(model.narrative_calls, 2)

    def test_salary_band_from_five_monthly_postings(self):
        postings = [posting(i, low=10_000 * i, high=10_000 * i, currency="INR", period="monthly")
                    for i in range(1, 6)]
        brief = analyze_market(SkillModel(), state(postings))
        self.assertEqual(brief.compensation.disclosure_share, 1)
        self.assertEqual(brief.compensation.median, 360_000)
        self.assertEqual(brief.recommendations.salary_band.minimum, 240_000)
        self.assertEqual(brief.recommendations.salary_band.maximum, 480_000)
