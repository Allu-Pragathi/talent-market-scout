from typing import Literal

from typing_extensions import NotRequired, TypedDict

from pydantic import BaseModel, Field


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
    attempts: NotRequired[list[SearchAttempt]]
    postings: NotRequired[list[Posting]]
    notes: NotRequired[list[str]]
    brief: NotRequired[dict]
