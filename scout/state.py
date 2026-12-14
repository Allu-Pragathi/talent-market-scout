from datetime import date
from operator import add
from typing import Annotated, Literal

from typing_extensions import NotRequired, TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class HiringRequest(BaseModel):
    role: str = Field(min_length=1, max_length=100)
    location: str = Field(min_length=1, max_length=100)
    country_code: str = Field(pattern=r"^[A-Z]{2}$")
    seniority: str | None = None
    work_mode: Literal["remote", "hybrid", "on-site"] | None = None
    currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")


class IntakeAssessment(BaseModel):
    request: HiringRequest | None = None
    questions: list[str] = Field(default_factory=list, max_length=3)


class TitleVariants(BaseModel):
    titles: list[str] = Field(max_length=3)


class SearchPlanDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["approve", "edit"]
    titles: list[str] | None = Field(default=None, min_length=1, max_length=4)
    location: str | None = Field(default=None, min_length=1, max_length=100)
    country_code: str | None = Field(default=None, pattern=r"^[A-Z]{2}$")
    work_mode: Literal["remote", "hybrid", "on-site"] | None = None
    start_date: str | None = None
    end_date: str | None = None
    target: int | None = Field(default=None, ge=1, le=60)

    @field_validator("start_date", "end_date")
    @classmethod
    def valid_date(cls, value: str | None) -> str | None:
        if value is not None:
            date.fromisoformat(value)
        return value

    @model_validator(mode="after")
    def edit_has_changes(self):
        if self.action == "edit" and not (self.model_fields_set - {"action"}):
            raise ValueError("An edit must include at least one plan field.")
        if self.action == "approve" and (self.model_fields_set - {"action"}):
            raise ValueError("An approval cannot include plan edits.")
        for field in ("titles", "location", "country_code", "start_date", "end_date", "target"):
            if field in self.model_fields_set and getattr(self, field) is None:
                raise ValueError(f"{field} cannot be null when editing the plan.")
        return self


class SearchPlan(TypedDict):
    titles: list[str]
    location: str
    country_code: str
    work_mode: Literal["remote", "hybrid", "on-site"] | None
    start_date: str
    end_date: str
    target: int


class Posting(TypedDict):
    id: str
    title: str
    employer: str
    url: str
    location: str
    description: str
    posted_date: str | None
    salary_min: float | None
    salary_max: float | None
    salary_currency: str | None
    salary_period: str | None
    salary_is_predicted: bool | None
    source: str


class Clarification(TypedDict):
    questions: list[str]
    answer: str


class SearchAttempt(TypedDict):
    plan: SearchPlan
    queries: list[dict[str, str | int]]
    new_postings: int
    errors: list[str]
    source_results: NotRequired[list[dict[str, str | int]]]


class SkillBatchResult(TypedDict):
    index: int
    skills: dict[str, dict[str, str]]
    warnings: list[str]


class ResolvedRequest(TypedDict):
    role: str
    location: str
    country_code: str
    seniority: str | None
    work_mode: Literal["remote", "hybrid", "on-site"] | None
    currency: str | None


class ScoutState(TypedDict):
    original_request: str
    questions: NotRequired[list[str]]
    clarifications: NotRequired[list[Clarification]]
    request: NotRequired[ResolvedRequest]
    plan: NotRequired[SearchPlan]
    plan_needs_approval: NotRequired[bool]
    plan_decision: NotRequired[Literal["approved", "edited"]]
    currency_preference_source: NotRequired[Literal["request", "store"]]
    attempts: NotRequired[list[SearchAttempt]]
    postings: NotRequired[list[Posting]]
    notes: NotRequired[list[str]]
    skill_batch_results: NotRequired[Annotated[list[SkillBatchResult], add]]
    brief: NotRequired[dict]
