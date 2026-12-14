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


def _remote_location_eligible(location: str, country: str) -> bool:
    value = location.casefold().strip()
    if not value or value == "remote" or any(term in value for term in ("worldwide", "anywhere", "global", "apac")):
        return True
    if country == "IN":
        return any(term in value for term in ("india", "indian", "asia pacific"))
    # Keep broadly remote feeds only when they do not explicitly restrict another market.
    restricted = ("us only", "usa only", "united states only", "canada only", "uk only", "europe only")
    return not any(term in value for term in restricted)


class JobsClient:
    def __init__(self, client: httpx.Client, provider: str):
        if provider not in {"youth4work", "himalayas", "adzuna", "multi", "jobsforceindia", "jobicy", "remoteok", "jobvetta"}:
            raise ValueError("Unknown jobs provider.")
        self.client = client
        self.provider = provider
        self.himalayas_key = getenv("HIMALAYAS_API_KEY")
        self.remote_pages: dict[tuple[str, str, int], dict] = {}
        self.adzuna_id = getenv("ADZUNA_APP_ID")
        self.adzuna_key = getenv("ADZUNA_APP_KEY")
        self.jobvetta_key = getenv("JOBVETTA_API_KEY", "").strip()
        self.children = {}
        self.last_errors: list[str] = []
        self.last_source_counts: dict[str, int] = {}
        if provider == "multi":
            providers = ("youth4work", "jobsforceindia", "himalayas", "jobicy", "remoteok", "jobvetta")
            self.children = {name: JobsClient(client, name) for name in providers}
            if self.adzuna_id and self.adzuna_key:
                self.children["adzuna"] = JobsClient(client, "adzuna")
        if provider == "adzuna" and not (self.adzuna_id and self.adzuna_key):
            raise ValueError("Set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env.")

    def scope(self, plan: SearchPlan) -> str:
        if self.provider == "multi":
            adzuna = self.children.get("adzuna")
            has_adzuna = bool(adzuna and adzuna.adzuna_id and adzuna.adzuna_key)
            if plan["country_code"] == "IN" and plan.get("work_mode") != "remote":
                providers = "Youth4work and JobsForce India" + (", plus Jobvetta" if self.children["jobvetta"].jobvetta_key else "")
                if has_adzuna:
                    providers += ", plus Adzuna"
                return (f"India city sample from {providers}. JobsForce India supports city and work-mode filters. "
                        "Every displayed Adzuna ad links to Adzuna attribution. Remote-only sources are added only for remote requests; Firecrawl/Hirebase remains the seven-day fallback.")
            if plan.get("work_mode") != "remote":
                if has_adzuna:
                    return f"Adzuna city sample for {plan['location']}, {plan['country_code']}; displayed Adzuna ads are attributed to Adzuna."
                return "No configured public source provides reliable local postings for this country and work mode. Specify a remote role or an India city search."
            providers = "JobsForce India, Himalayas, Jobicy, and Remote OK" + (", plus Jobvetta" if self.children["jobvetta"].jobvetta_key else "")
            if has_adzuna:
                providers += ", plus Adzuna"
            return (f"Remote sample from {providers} where eligible for the requested country. "
                    "Displayed Adzuna ads are attributed to Adzuna. These are remote feeds and do not represent local on-site vacancies; Firecrawl/Hirebase remains the seven-day fallback.")
        if self.provider == "himalayas":
            return (
                f"Himalayas (https://himalayas.app) supplies remote postings available in "
                f"{plan['country_code']}, including worldwide listings."
            )
        if self.provider == "youth4work":
            return f"Youth4work postings for {plan['location']}. The public feed covers Indian cities."
        return f"Adzuna postings for {plan['location']}, {plan['country_code']}."

    def _sources(self, plan: SearchPlan) -> list["JobsClient"]:
        if self.provider != "multi":
            return [self]
        mode, country = plan.get("work_mode"), plan["country_code"]
        adzuna = self.children.get("adzuna")
        has_adzuna = bool(adzuna and adzuna.adzuna_id and adzuna.adzuna_key)

        def add_adzuna(sources: list[JobsClient]) -> list[JobsClient]:
            if has_adzuna and adzuna not in sources:
                sources.append(adzuna)
            return sources
        if country == "IN" and mode != "remote":
            sources = [self.children["jobsforceindia"], self.children["youth4work"]] if mode is None else [self.children["jobsforceindia"]]
            if self.children["jobvetta"].jobvetta_key:
                sources.append(self.children["jobvetta"])
            return add_adzuna(sources)
        if mode == "remote":
            sources = [self.children[n] for n in ("jobsforceindia", "himalayas", "jobicy", "remoteok")]
            if self.children["jobvetta"].jobvetta_key:
                sources.append(self.children["jobvetta"])
            return add_adzuna(sources)
        sources = []
        if self.children["jobvetta"].jobvetta_key:
            sources.append(self.children["jobvetta"])
        return add_adzuna(sources)

    def _request(
        self, url: str, *, params: dict | None = None, headers: dict | None = None, body: dict | None = None,
    ) -> Any:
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
        if not isinstance(payload, (dict, list)):
            raise JobsError(f"{self.provider}: unexpected API response.")
        return payload

    def search(self, plan: SearchPlan, title: str, page: int) -> list[Posting]:
        country = plan["country_code"]
        if self.provider == "multi":
            self.last_errors = []
            self.last_source_counts = {}
            merged: list[Posting] = []
            seen: set[str] = set()
            sources = self._sources(plan)
            if not sources:
                self.last_errors.append("No configured source covers this location and work mode.")
            for source in sources:
                try:
                    source_postings = source.search(plan, title, page)
                    self.last_source_counts[source.provider] = len(source_postings)
                    for posting in source_postings:
                        if posting["url"] not in seen:
                            seen.add(posting["url"])
                            merged.append(posting)
                except JobsError as error:
                    self.last_source_counts[source.provider] = 0
                    self.last_errors.append(str(error))
            if not merged and self.last_errors:
                raise JobsError("; ".join(self.last_errors))
            return merged

        if self.provider == "jobsforceindia":
            if plan["country_code"] != "IN":
                raise JobsError("JobsForce India covers India only.")
            params: dict[str, Any] = {"q": title, "city": plan["location"], "page": page, "per_page": 20}
            if plan.get("work_mode"):
                params["work_mode"] = {"on-site": "onsite"}.get(plan["work_mode"], plan["work_mode"])
            age = (date.fromisoformat(plan["end_date"]) - date.fromisoformat(plan["start_date"])).days
            params["posted_within_days"] = min(30, max(1, age))
            payload = self._request("https://jobsforceindia.com/api/public/v1/jobs", params=params)
            rows = payload.get("results") if isinstance(payload, dict) else None
        elif self.provider == "jobvetta":
            if not self.jobvetta_key:
                raise JobsError("jobvetta: set JOBVETTA_API_KEY to enable this source.")
            max_age = (date.fromisoformat(plan["end_date"]) - date.fromisoformat(plan["start_date"])).days
            endpoint = "/jobs/remote" if plan.get("work_mode") == "remote" else "/jobs"
            headers = {"Authorization": f"Bearer {self.jobvetta_key}"}
            payload = self._request("https://api.jobvetta.com/v1" + endpoint, headers=headers, params={
                "q": title, "location": plan["location"], "days": max_age,
                "limit": 25, "offset": (page - 1) * 25,
            })
            rows = payload.get("jobs") if isinstance(payload, dict) else None
        elif self.provider == "jobicy":
            if country == "IN":
                geo = "apac"
            else:
                geo = "anywhere"
            payload = self._request("https://jobicy.com/api/jobs", params={"count": 50, "tag": title, "geo": geo})
            rows = payload.get("jobs") if isinstance(payload, dict) else None
        elif self.provider == "remoteok":
            payload = self._request("https://remoteok.com/api", params={"tag": re.sub(r"[^a-z0-9-]", "", title.casefold().replace(" ", "-"))},
                                    headers={"User-Agent": "TalentMarketScout/1.0 (job research)"})
            rows = payload[1:] if isinstance(payload, list) else None
            if rows is not None:
                rows = [r for r in rows if isinstance(r, dict) and _remote_location_eligible(_text(r.get("location")), plan["country_code"])]
        elif self.provider == "himalayas":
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
                    "where": "remote" if plan.get("work_mode") == "remote" else plan["location"],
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
            if self.provider == "jobicy" and not _remote_location_eligible(_text(row.get("jobGeo")), country):
                continue
            expires = _date(row.get("expiryDate")) if self.provider == "himalayas" else None
            if expires and expires < plan["end_date"]:
                continue
            posting = self._normalize(row, plan["country_code"])
            if self.provider == "adzuna" and plan.get("work_mode") == "remote" and posting and not re.search(
                r"\b(remote|work from home|home-based|home based)\b",
                f"{posting['location']} {posting['title']} {posting['description']}", re.IGNORECASE,
            ):
                continue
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
        elif self.provider == "jobvetta":
            title = _text(row.get("title"))
            url = _text(row.get("url"))
            identifier = _text(row.get("job_id")) or url
            employer = _text(row.get("company"))
            location = _text(row.get("location"))
            description = _text(row.get("description"))
            posted = _date(row.get("created_at"))
            low, high = _salary(row.get("salary_min")), _salary(row.get("salary_max"))
            currency, period = _text(row.get("salary_currency")).upper(), _text(row.get("salary_period"))
            predicted = False if low else None
        elif self.provider == "jobsforceindia":
            title = _text(row.get("title"))
            hiring = row.get("hiring") if isinstance(row.get("hiring"), dict) else {}
            employer = _text(hiring.get("display")) or ("Recruitment agency" if hiring.get("type") == "agency" else "Unknown employer")
            place = row.get("location") if isinstance(row.get("location"), dict) else {}
            location = ", ".join(filter(None, [_text(place.get("city")), _text(place.get("state")), _text(place.get("country"))]))
            url = _text(row.get("url")) or _text(row.get("apply_url"))
            identifier = str(row.get("id") or url)
            posted = _date(row.get("posted_date"))
            salary = row.get("salary") if isinstance(row.get("salary"), dict) else {}
            low, high = _salary(salary.get("min")), _salary(salary.get("max"))
            currency, period, predicted = _text(salary.get("currency")).upper(), _text(salary.get("period")), False if low else None
        elif self.provider == "jobicy":
            title = _text(row.get("jobTitle"))
            url = _text(row.get("url"))
            identifier = str(row.get("id") or url)
            employer = _text(row.get("companyName"))
            location = "Remote — " + (_text(row.get("jobGeo")) or "location not specified")
            posted = _date(row.get("pubDate"))
            description = _text(row.get("jobDescription"))
            low, high = _salary(row.get("salaryMin")), _salary(row.get("salaryMax"))
            currency = _text(row.get("salaryCurrency")).upper()
            period, predicted = _text(row.get("salaryPeriod")), False if low else None
        elif self.provider == "remoteok":
            title = _text(row.get("position"))
            description = _text(row.get("description"))
            url = _text(row.get("url"))
            identifier = str(row.get("id") or url)
            employer = _text(row.get("company"))
            location = "Remote — " + (_text(row.get("location")) or "location not specified")
            posted = _date(row.get("date"))
            low, high = _salary(row.get("salary_min")), _salary(row.get("salary_max"))
            currency, period, predicted = "", "", False if low else None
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
            period = "annual"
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
