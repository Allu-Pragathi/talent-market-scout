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
        "id": f"job-{number}", "title": f"Data Analyst {number}", "employer": f"Employer {number % 6}",
        "location": "Bangalore", "url": f"https://example.com/jobs/{number}", "description": description,
        "posted_date": "2026-12-10", "salary_min": low, "salary_max": high, "salary_currency": currency,
        "salary_period": period, "salary_is_predicted": predicted, "source": "fixture",
    }


def state(postings, currency=None, location="Bangalore"):
    return {
        "original_request": f"Data Analyst, {location}",
        "request": {"role": "Data Analyst", "location": location, "country_code": "IN", "currency": currency},
        "plan": {"start_date": "2026-11-12", "end_date": "2026-12-12", "location": location},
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
        self.assertIsNone(brief.compensation.median)
        self.assertIsNone(brief.compensation.lower_quartile)
        self.assertIsNone(brief.compensation.upper_quartile)
        self.assertEqual(brief.compensation.observed_values, [52000.0, 60000.0])
        self.assertIsNone(brief.recommendations.salary_band)
        self.assertEqual(brief.insights[0].confidence, "Low")
        self.assertEqual(MarketBrief.model_validate_json(brief.model_dump_json()), brief)
        markdown = render_markdown(brief)
        self.assertIn("INR 52,000.00", markdown)
        self.assertNotIn("INR 56,000.00", markdown)
        self.assertIn("Observed annual midpoints", markdown)
        self.assertNotIn("Median annual midpoint", markdown)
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
                    row=item["row"], skills=["Decision Making", "Problem Solving", "Coding", "Testing", "Python"]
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
        self.assertEqual(favourable.hiring_outlook.rating, "Competitive")
        self.assertEqual(favourable.hiring_outlook.evidence_level, "Thin")
        self.assertIn("provisional", favourable.hiring_outlook.reason)

        favourable_sample = [posting(index) | {"posted_date": "2026-12-05"} for index in range(12)]
        favourable = analyze_market(model, state(favourable_sample))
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
        brief = analyze_market(model, state([posting(1)]))
        self.assertEqual(model.narrative_calls, 2)
        self.assertGreaterEqual(len(brief.summary), 2)
        self.assertTrue(brief.insights)

    def test_reposts_are_removed_after_employer_and_location_normalization(self):
        first = posting(1) | {"employer": "Acme Technologies, Inc.", "title": "Data Analyst II"}
        repost = posting(2) | {"employer": "Acme Technologies LLC", "title": "Data-Analyst II", "posted_date": "2026-12-11"}
        separate = posting(3) | {"employer": "Google LLC", "title": "Software Engineer"}
        alias_repost = posting(4) | {"employer": "Alphabet Inc.", "title": "Software Engineer"}
        brief = analyze_market(SkillModel(), state([first, repost, separate, alias_repost]))
        self.assertEqual(brief.demand.posting_count, 2)
        self.assertEqual(brief.run_notes.duplicate_postings_removed, 2)
        self.assertEqual(brief.demand.top_employers[0].name, "Acme Technologies")
        self.assertIn("**Reposts removed:** 2", render_markdown(brief))

    def test_out_of_scope_postings_are_dropped_and_not_counted_as_reposts(self):
        items = [posting(1), posting(2) | {"location": "Hyderabad, Telangana"}]
        brief = analyze_market(SkillModel(), state(items))
        self.assertEqual(brief.demand.posting_count, 1)
        self.assertEqual(brief.run_notes.duplicate_postings_removed, 0)
        self.assertEqual([item.location for item in brief.sources], ["Bangalore"])

    def test_state_scope_keeps_in_state_city_and_drops_other_state(self):
        in_state = posting(1) | {"location": "Bengaluru, Karnataka, India"}
        out_of_state = posting(2) | {"location": "Hyderabad, Telangana, India"}
        brief = analyze_market(SkillModel(), state([in_state, out_of_state], location="Karnataka"))
        self.assertEqual(brief.demand.posting_count, 1)
        self.assertEqual(brief.sources[0].location, "Bengaluru, Karnataka, India")

    def test_sparse_salary_values_are_visible_but_statistics_are_hidden(self):
        items = [posting(i, low=50000 * i, high=50000 * i, period="annual", currency="INR") for i in range(1, 5)]
        brief = analyze_market(SkillModel(), state(items))
        self.assertIsNone(brief.compensation.median)
        self.assertEqual(brief.compensation.observed_values, [50000, 100000, 150000, 200000])
        self.assertIn("INR 200,000.00", render_markdown(brief))

    def test_sparse_salary_narrative_cannot_reintroduce_median_claim(self):
        class MedianClaimModel(SkillModel):
            @staticmethod
            def write_narrative(messages):
                payload = json.loads(messages[-1][1])
                return BriefNarrative(summary=["The median is a useful market signal.", "Observed sample only."],
                                      insights=[NarrativeInsight(fact_id=fact["id"], statement=fact["statement"])
                                                for fact in payload["facts"]],
                                      suggested_title=payload["title_candidates"][0])
        brief = analyze_market(MedianClaimModel(), state([posting(1, low=50000, high=50000,
                                                                    period="annual", currency="INR")]))
        self.assertNotIn("median", " ".join(brief.summary).casefold())
        self.assertNotIn("quartile", " ".join(item.statement for item in brief.insights).casefold())

    def test_skill_coverage_is_computed_and_low_coverage_is_directional(self):
        class SparseSkillModel(SkillModel):
            def extract(self, messages):
                rows = json.loads(messages[-1][1])
                return SkillBatch(postings=[ExtractedSkills(row=row["row"], skills=["Python"] if row["row"] == 0 else [])
                                             for row in rows])
        brief = analyze_market(SparseSkillModel(), state([posting(i) for i in range(10)]))
        python = next(skill for skill in brief.skills if skill.name == "Python")
        self.assertEqual(python.coverage, 0.1)
        self.assertTrue(python.directional)
        self.assertIn("10% coverage", brief.insights[-1].statement)

    def test_core_four_insights_remain_when_model_omits_them(self):
        class OmittingModel(SkillModel):
            @staticmethod
            def write_narrative(messages):
                payload = json.loads(messages[-1][1])
                fact = payload["facts"][3]
                return BriefNarrative(summary=[fact["statement"], "Sample summary."],
                                      insights=[NarrativeInsight(fact_id=fact["id"], statement=fact["statement"])],
                                      suggested_title=payload["title_candidates"][0])
        brief = analyze_market(OmittingModel(), state([posting(i) for i in range(12)]))
        joined = " ".join(item.statement for item in brief.insights)
        self.assertIn("search returned", joined)
        self.assertIn("last 30 days", joined)
        self.assertIn("pay was disclosed", joined)
        self.assertIn("coverage", joined)

    def test_directional_run_note_uses_overall_evidence_not_first_insight(self):
        class LowSkillFirst(SkillModel):
            @staticmethod
            def write_narrative(messages):
                payload = json.loads(messages[-1][1])
                fact = payload["facts"][-1]
                return BriefNarrative(summary=[payload["facts"][0]["statement"], fact["statement"]],
                                      insights=[NarrativeInsight(fact_id=fact["id"], statement=fact["statement"])],
                                      suggested_title=payload["title_candidates"][0])
            def extract(self, messages):
                rows = json.loads(messages[-1][1])
                return SkillBatch(postings=[ExtractedSkills(row=row["row"], skills=["Python"] if row["row"] == 0 else [])
                                             for row in rows])
        brief = analyze_market(LowSkillFirst(), state([posting(i) for i in range(12)]))
        self.assertEqual(brief.hiring_outlook.evidence_level, "Moderate")
        self.assertFalse(any("Treat the job title and any recommended skills as directional" in note
                             for note in brief.run_notes.assumptions))

    def test_salary_band_from_five_monthly_postings(self):
        postings = [posting(i, low=10_000 * i, high=10_000 * i, currency="INR", period="monthly")
                    for i in range(1, 6)]
        brief = analyze_market(SkillModel(), state(postings))
        self.assertEqual(brief.compensation.disclosure_share, 1)
        self.assertEqual(brief.compensation.median, 360_000)
        self.assertEqual(brief.recommendations.salary_band.minimum, 240_000)
        self.assertEqual(brief.recommendations.salary_band.maximum, 480_000)
