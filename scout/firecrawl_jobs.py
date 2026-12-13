from datetime import date, timedelta
from html import unescape
import re
from urllib.parse import urlsplit

import httpx

from scout.jobs import JobsError, _date, _indian_city, _salary, _text
from scout.state import Posting, ResolvedRequest

SOURCE = "firecrawl:hirebase"
LIMIT = 5


def recent_start(end_date: str) -> str:
    return (date.fromisoformat(end_date) - timedelta(days=6)).isoformat()


def posting_keys(posting: Posting) -> tuple[str, tuple[str, str]]:
    url = urlsplit(posting["url"])
    name, employer = (
        " ".join(re.findall(r"[^\W_]+", value.casefold()))
        for value in (posting["title"], posting["employer"])
    )
    return f"{url.netloc.lower()}{url.path.rstrip('/')}", (name, employer)


def search_recent(client: httpx.Client, key: str, request: ResolvedRequest, end: str) -> list[Posting]:
    city = _indian_city(request["location"])
    start = recent_start(end)
    options = {
        "job_titles": [request["role"]],
        "geo_locations": [{"city": city.title(), "country": "India"}],
        "date_posted_from": start,
        "date_posted_to": end,
        "sort_by": "date_posted",
        "page": 1,
        "limit": LIMIT,
    }
    mode = {"remote": "Remote", "on-site": "In-Person", "hybrid": "Hybrid"}.get(request.get("work_mode"))
    if mode:
        options["location_types"] = [mode]
    try:
        response = client.post(
            "https://api.firecrawl.dev/v2/scrape",
            headers={"Authorization": f"Bearer {key}"},
            json={"alexandria": {"provider": "hirebase", "capability": "jobs/search", "options": options}},
            follow_redirects=False,
        )
        response.raise_for_status()
        payload = response.json()
        rows = payload["data"]["alexandria"][0]["data"]["jobs"]
        if not payload.get("success") or not isinstance(rows, list):
            raise ValueError("Unexpected Firecrawl envelope")
    except httpx.HTTPStatusError as error:
        raise JobsError(f"Firecrawl/Hirebase HTTP {error.response.status_code}.") from None
    except httpx.TimeoutException:
        raise JobsError("Firecrawl/Hirebase request timed out.") from None
    except httpx.RequestError:
        raise JobsError("Could not reach Firecrawl/Hirebase.") from None
    except (KeyError, IndexError, TypeError, ValueError):
        raise JobsError("Firecrawl/Hirebase did not return a usable posting list. Check provider access.") from None

    title_phrase = " ".join(re.findall(r"[^\W_]+", request["role"].casefold()))
    postings = []
    for row in rows:
        if not isinstance(row, dict) or row.get("expired") is True:
            continue
        title, employer, url = (_text(row.get(field)) for field in ("job_title", "company_name", "application_link"))
        posted = _date(row.get("date_posted"))
        locations = row.get("locations")
        if not posted or not start <= posted <= end or not isinstance(locations, list):
            continue
        if not any(isinstance(loc, dict) and _indian_city(_text(loc.get("city"))) == city
                   and _text(loc.get("country")).casefold() in {"india", "in"} for loc in locations):
            continue
        normalized_title = " ".join(re.findall(r"[^\W_]+", title.casefold()))
        if not title_phrase or f" {title_phrase} " not in f" {normalized_title} ":
            continue
        try:
            link = urlsplit(url)
        except ValueError:
            continue
        if link.scheme not in {"http", "https"} or not link.hostname:
            continue
        if mode and _text(row.get("location_type")).casefold() != mode.casefold():
            continue
        pay = row.get("salary_annual")
        if not isinstance(pay, dict) or row.get("salary_flags"):
            pay = {}
        postings.append(Posting(
            id=f"{SOURCE}:{_text(row.get('_id')) or url}", title=title, employer=employer or "Unknown employer",
            url=url, location=city.title(),
            description=" ".join(unescape(re.sub(r"<[^>]*>", " ", _text(row.get("description")))).split()),
            posted_date=posted, salary_min=_salary(pay.get("min")), salary_max=_salary(pay.get("max")),
            salary_currency=_text(pay.get("currency")).upper() or None, salary_period="annual" if pay else None,
            salary_is_predicted=None, source=SOURCE,
        ))
    return postings
