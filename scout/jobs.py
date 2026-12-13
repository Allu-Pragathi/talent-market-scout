import re
from datetime import UTC, date, datetime
from math import isfinite
from os import getenv
from typing import Any
from urllib.parse import urlparse

import httpx

from scout.state import Posting, SearchPlan


class JobsError(RuntimeError):
    """A provider failure safe to display without request URLs or credentials."""


def _date(value: Any) -> str | None:
    try:
        if isinstance(value, (int, float)) and value > 0:
            return datetime.fromtimestamp(value, tz=UTC).date().isoformat()
        if isinstance(value, str):
            return date.fromisoformat(value[:10]).isoformat()
    except (ValueError, OSError, OverflowError):
        pass
    return None


def _salary(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if isfinite(number) and number > 0 else None


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _indian_city(location: str) -> str:
    city = location.split(",", 1)[0].strip().casefold()
    return "bangalore" if city == "bengaluru" else city


class JobsClient:
    def __init__(self, client: httpx.Client, provider: str):
        if provider not in {"youth4work", "himalayas", "adzuna"}:
            raise ValueError("Choose youth4work, himalayas, or adzuna as the jobs provider.")
        self.client = client
        self.provider = provider
        self.himalayas_key = getenv("HIMALAYAS_API_KEY")
        self.remote_pages: dict[tuple[str, str, int], dict] = {}
        self.adzuna_id = getenv("ADZUNA_APP_ID")
        self.adzuna_key = getenv("ADZUNA_APP_KEY")
        if provider == "adzuna" and not (self.adzuna_id and self.adzuna_key):
            raise ValueError("Set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env.")

    def scope(self, plan: SearchPlan) -> str:
        if self.provider == "himalayas":
            return (
                f"Himalayas (https://himalayas.app) supplies remote postings available in "
                f"{plan['country_code']}, including worldwide listings."
            )
        if self.provider == "youth4work":
            return f"Youth4work postings for {plan['location']}. The public feed covers Indian cities."
        return f"Adzuna postings for {plan['location']}, {plan['country_code']}."

    def _request(
        self, url: str, *, params: dict | None = None, headers: dict | None = None, body: dict | None = None,
    ) -> dict:
        try:
            if body is None:
                response = self.client.get(url, params=params, headers=headers)
            else:
                response = self.client.post(url, json=body)
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            message = "rate limit (HTTP 429). Try again later." if status == 429 else f"HTTP {status}."
            raise JobsError(f"{self.provider}: {message}") from None
        except httpx.TimeoutException:
            raise JobsError(f"{self.provider}: request timed out.") from None
        except httpx.RequestError:
            raise JobsError(f"{self.provider}: could not reach the API.") from None
        except ValueError:
            raise JobsError(f"{self.provider}: invalid JSON response.") from None
        if not isinstance(payload, dict):
            raise JobsError(f"{self.provider}: unexpected API response.")
        return payload

    def search(self, plan: SearchPlan, title: str, page: int) -> list[Posting]:
        if self.provider == "himalayas":
            page_key = (title, plan["country_code"], page)
            if page_key not in self.remote_pages:
                headers = {"Authorization": f"Bearer {self.himalayas_key}"} if self.himalayas_key else None
                payload = self._request(
                    "https://himalayas.app/jobs/api/search",
                    params={"q": title, "country": plan["country_code"], "page": page},
                    headers=headers,
                )
                if not isinstance(payload.get("jobs"), list):
                    raise JobsError("himalayas: response had no postings list.")
                self.remote_pages[page_key] = payload
            payload = self.remote_pages[page_key]
            rows = payload.get("jobs")
        elif self.provider == "youth4work":
            if plan["country_code"] != "IN":
                raise JobsError("Youth4work covers Indian cities only.")
            city = _indian_city(plan["location"])
            payload = self._request(
                "https://mcp.youth4work.com/api/v1/public/tools/search_jobs",
                body={"query": title, "city": city.title(), "page": page},
            )
            rows = payload.get("results")
            if isinstance(rows, list):
                rows = [
                    row for row in rows
                    if isinstance(row, dict) and _indian_city(_text(row.get("city"))) == city
                ]
        else:
            country = plan["country_code"].lower()
            max_age = date.fromisoformat(plan["end_date"]) - date.fromisoformat(plan["start_date"])
            payload = self._request(
                f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}",
                params={
                    "app_id": self.adzuna_id,
                    "app_key": self.adzuna_key,
                    "results_per_page": 20,
                    "what": title,
                    "where": plan["location"],
                    "max_days_old": max_age.days,
                },
            )
            rows = payload.get("results")
        if not isinstance(rows, list):
            raise JobsError(f"{self.provider}: response had no postings list.")
        postings = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            expires = _date(row.get("expiryDate")) if self.provider == "himalayas" else None
            if expires and expires < plan["end_date"]:
                continue
            posting = self._normalize(row, plan["country_code"])
            if posting and (
                posting["posted_date"] is None
                or plan["start_date"] <= posting["posted_date"] <= plan["end_date"]
            ):
                postings.append(posting)
        return postings

    def _normalize(self, row: dict, country: str) -> Posting | None:
        title = _text(row.get("title"))
        description = _text(row.get("description"))
        if self.provider == "himalayas":
            url = _text(row.get("applicationLink"))
            identifier = _text(row.get("guid")) or url
            employer = _text(row.get("companyName"))
            locations = row.get("locationRestrictions")
            restrictions = ", ".join(item for item in locations if isinstance(item, str)) if isinstance(locations, list) else ""
            location = f"Remote — {restrictions or 'worldwide'}" if isinstance(locations, list) else "Remote"
            posted = _date(row.get("pubDate"))
            low, high = _salary(row.get("minSalary")), _salary(row.get("maxSalary"))
            currency = _text(row.get("currency")).upper()
            period = _text(row.get("salaryPeriod"))
            predicted = None
        elif self.provider == "youth4work":
            url = _text(row.get("url"))
            raw_id = row.get("id")
            identifier = str(raw_id) if isinstance(raw_id, (int, str)) and raw_id else url
            employer = _text(row.get("company"))
            location = _text(row.get("city"))
            posted = _date(row.get("posted"))
            skills = _text(row.get("skills"))
            description = "\n".join(part for part in [description, f"Listed skills: {skills}" if skills else ""] if part)
            salary = re.fullmatch(r"(\d+(?:\.\d+)?)(?:\s*[-–]\s*(\d+(?:\.\d+)?))?", _text(row.get("salaryLakhsPerYear")))
            low = _salary(float(salary[1]) * 100_000) if salary else None
            high = _salary(float(salary[2]) * 100_000) if salary and salary[2] else low
            currency, period = ("INR", "annual") if low else ("", "")
            predicted = False if low else None
        else:
            url = _text(row.get("redirect_url"))
            raw_id = row.get("id")
            identifier = str(raw_id) if isinstance(raw_id, (int, str)) and raw_id else url
            company, place = row.get("company"), row.get("location")
            employer = _text(company.get("display_name")) if isinstance(company, dict) else ""
            location = _text(place.get("display_name")) if isinstance(place, dict) else ""
            posted = _date(row.get("created"))
            low, high = _salary(row.get("salary_min")), _salary(row.get("salary_max"))
            currency = {"AU": "AUD", "CA": "CAD", "GB": "GBP", "IN": "INR", "US": "USD"}.get(country, "")
            period = ""
            flag = str(row.get("salary_is_predicted")).lower()
            predicted = {"1": True, "0": False, "true": True, "false": False}.get(flag)
        if not title or urlparse(url).scheme not in {"https", "http"}:
            return None
        return Posting(
            id=f"{self.provider}:{identifier}",
            title=title,
            employer=employer or "Unknown employer",
            url=url,
            location=location,
            description=description,
            posted_date=posted,
            salary_min=low,
            salary_max=high,
            salary_currency=currency if re.fullmatch(r"[A-Z]{3}", currency) else None,
            salary_period=period or None,
            salary_is_predicted=predicted,
            source=self.provider,
        )
