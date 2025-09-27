from __future__ import annotations

import os
import re
import logging
from typing import Any, Dict, List, Optional, Tuple

from flask import Flask, jsonify, request
import requests
from googleapiclient.discovery import build
import google.generativeai as genai  # Gemini for domain prediction


# Optional: use MCP FastMCP if available so this file can also act as an MCP server
try:
    from mcp.server import FastMCP
except Exception:  # pragma: no cover - MCP not strictly required for HTTP mode
    FastMCP = None  # type: ignore


# --- Configuration & App Setup ---

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("people_finder_mcp")

app = Flask(__name__)

# Load environment variables from local .env if present
def _log_env_status() -> None:
    try:
        def status(k: str) -> str:
            return "set" if os.getenv(k) else "missing"
        logger.info(
            "ENV status — GOOGLE_API_KEY:%s SEARCH_ENGINE_ID:%s HUNTER_API_KEY:%s GEMINIAPI_KEY:%s",
            status("GOOGLE_API_KEY"), status("SEARCH_ENGINE_ID"), status("HUNTER_API_KEY"), status("GEMINIAPI_KEY")
        )
    except Exception:
        logger.debug("Could not log env status", exc_info=True)

try:
    from dotenv import load_dotenv, find_dotenv  # type: ignore
    # Load .env from this module's directory
    _ENV_DIR = os.path.dirname(__file__)
    _ENV_PATH = os.path.join(_ENV_DIR, ".env")
    if os.path.exists(_ENV_PATH):
        load_dotenv(_ENV_PATH, override=True)
    # Also attempt to load nearest .env in parent directories (e.g., project root)
    _FOUND = find_dotenv(usecwd=True)
    if _FOUND:
        load_dotenv(_FOUND, override=True)
    _log_env_status()
except Exception:
    # dotenv is optional; environment can be set by the runtime
    pass


def _get_env(name: str) -> Optional[str]:
    value = os.getenv(name)
    if value is None or str(value).strip() == "":
        return None
    return value


# --- Google Custom Search ---

def build_search_query(company: str, location: str, roles: List[str]) -> str:
    roles_clean = [r for r in (roles or []) if isinstance(r, str) and r.strip()]
    roles_query = " OR ".join([f'"{r.strip()}"' for r in roles_clean]) if roles_clean else ""
    if roles_query:
        roles_query = f"({roles_query})"
    # Example: site:linkedin.com/in "Google" "New York" ("Recruiter" OR "Engineering Manager")
    base = f'site:linkedin.com/in "{company}" "{location}"'
    return f"{base} {roles_query}".strip()


def google_cse_search(query: str, max_results: int = 20) -> List[Dict[str, Any]]:
    api_key = _get_env("GOOGLE_API_KEY")
    search_engine_id = _get_env("SEARCH_ENGINE_ID")
    if not api_key or not search_engine_id:
        raise RuntimeError("Missing GOOGLE_API_KEY or SEARCH_ENGINE_ID environment variables")

    # Google CSE returns up to 10 results per call
    items: List[Dict[str, Any]] = []
    try:
        service = build("customsearch", "v1", developerKey=api_key)
        start_index = 1
        while len(items) < max_results and start_index <= 91:  # 10 pages max safeguard
            num = min(10, max_results - len(items))
            response = (
                service.cse().list(q=query, cx=search_engine_id, num=num, start=start_index).execute()
            )
            page_items = response.get("items", [])
            if not page_items:
                break
            items.extend(page_items)
            start_index += len(page_items)
    except Exception as e:
        logger.exception("Google CSE query failed: %s", e)
        raise
    return items[:max_results]


# --- Parsing Helpers ---

def _titlecase_name(name: str) -> str:
    return " ".join([part.capitalize() for part in re.split(r"\s+", name) if part])


def parse_candidate_from_result(item: Dict[str, Any]) -> Dict[str, Optional[str]]:
    url = item.get("link")
    title = item.get("title") or ""
    snippet = item.get("snippet") or ""

    # Try extracting name from the result title (common format: "Jane Doe - Title - Company - LinkedIn")
    name_guess = None
    if title:
        name_guess = title.split(" - ")[0].strip()
        # Avoid generic words at the start
        if len(name_guess.split()) < 2 or "linkedin" in name_guess.lower():
            name_guess = None

    # Fallback to the vanity segment in URL
    if not name_guess and url:
        try:
            path = re.sub(r"https?://[^/]+/", "", url)
            segments = [seg for seg in path.split("/") if seg]
            if segments and segments[0] == "in" and len(segments) > 1:
                vanity = segments[1]
                vanity = vanity.split("?")[0]
                vanity = vanity.replace("-", " ")
                vanity = re.sub(r"\d+", "", vanity).strip()
                if vanity and len(vanity.split()) >= 2:
                    name_guess = _titlecase_name(vanity)
        except Exception:
            pass

    # Guess company and title fragments from the result title if possible
    company_guess = None
    title_guess = None
    if title:
        parts = [p.strip() for p in title.split(" - ") if p.strip()]
        if len(parts) >= 2:
            title_guess = parts[1]
        if len(parts) >= 3:
            company_guess = parts[2]

    return {
        "name": name_guess,
        "title_guess": title_guess,
        "company_guess": company_guess,
        "linkedin_url": url,
        "source_title": title,
        "source_snippet": snippet,
    }


def split_name(full_name: str) -> Tuple[Optional[str], Optional[str]]:
    if not full_name:
        return None, None
    parts = [p for p in full_name.split() if p]
    if len(parts) == 1:
        return parts[0], None
    return parts[0], parts[-1]


# --- (Removed) Apollo enrichment: switched to Hunter-only


# --- Hunter.io Email Finder ---

def _heuristic_domain_from_company(company: Optional[str]) -> Optional[str]:
    if not company:
        return None
    working = company.lower()
    # Remove common suffixes and punctuation
    working = re.sub(r"\b(incorporated|inc\.?|llc|ltd\.?|corp\.?|co\.?|company|the)\b", "", working)
    working = re.sub(r"[^a-z0-9\s&]", "", working)
    working = working.replace("&", " and ")
    words = [w for w in re.split(r"\s+", working) if w]
    if not words:
        return None
    slug = "".join(words)
    if not slug:
        return None
    return f"{slug}.com"


def _gemini_predict_domain(company: Optional[str]) -> Optional[str]:
    if not company:
        return None
    api_key = _get_env("GEMINIAPI_KEY") or _get_env("GEMINI_API_KEY") or _get_env("GOOGLE_AI_API_KEY")
    if not api_key:
        return None
    try:
        genai.configure(api_key=api_key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-pro-latest")
        prompt = (
            "Return ONLY the most likely primary web domain for this company in lowercase. "
            "If uncertain, guess the .com version. Do not include any extra words.\n\n"
            f"Company: {company}\nDomain:"
        )
        model = genai.GenerativeModel(model_name)
        resp = model.generate_content(prompt)
        text = (resp.text or "").strip()
        domain = text.split()[0] if text else ""
        if "." in domain and len(domain) <= 255 and not domain.lower().startswith("http"):
            return domain.lower()
    except Exception:
        logger.debug("Gemini domain prediction failed", exc_info=True)
    return None


def _openai_predict_domain(company: Optional[str]) -> Optional[str]:
    if not company:
        return None
    api_key = _get_env("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI  # type: ignore

        client = OpenAI(api_key=api_key)
        prompt = (
            "Given a company name, output ONLY the most likely primary web domain in lowercase. "
            "If uncertain, guess the .com version. Do not add explanations.\n\n"
            f"Company: {company}\nDomain:"
        )
        resp = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        domain = (resp.choices[0].message.content or "").strip().split()[0]
        if "." in domain and len(domain) <= 255 and not domain.lower().startswith("http"):
            return domain.lower()
    except Exception:
        logger.debug("OpenAI domain prediction failed", exc_info=True)
    return None


def hunter_email_finder(first_name: Optional[str], last_name: Optional[str], company: Optional[str]) -> Tuple[Optional[str], Optional[str], Optional[int]]:
    """Return (email, domain, score) using Hunter.io if possible."""
    api_key = _get_env("HUNTER_API_KEY")
    if not api_key or not first_name or not last_name:
        return None, None, None

    # Determine domain from company using Gemini first, then OpenAI, then heuristic
    domain = _gemini_predict_domain(company) or _openai_predict_domain(company) or _heuristic_domain_from_company(company)
    if not domain:
        return None, None, None

    try:
        params = {
            "first_name": first_name,
            "last_name": last_name,
            "domain": domain,
            "api_key": api_key,
        }
        resp = requests.get("https://api.hunter.io/v2/email-finder", params=params, timeout=15)
        if not resp.ok:
            logger.debug("Hunter.io non-OK response: %s %s", resp.status_code, resp.text)
            return None, domain, None
        data = resp.json() if resp.content else {}
        # Expected format per Hunter docs and example
        data_obj = (data.get("data") or {})
        email = data_obj.get("email")
        score = data_obj.get("score") if isinstance(data_obj.get("score"), int) else None
        if email and isinstance(email, str):
            return email, domain, score
    except Exception:
        logger.debug("Hunter.io request failed", exc_info=True)
    return None, domain, None


# --- Categorization & Filtering ---

RECRUITER_KEYWORDS = {
    "recruit", "talent", "sourcer", "people ops", "people operations", "staffing", "acquisition"
}
MANAGER_KEYWORDS = {
    "manager", "head", "lead", "director", "vp", "vice president", "chief", "cto", "cpo"
}


def looks_like_teammate(title: Optional[str], target_job_title: str) -> bool:
    if not title:
        return False
    # Simple keyword overlap between provided job title and candidate title
    def tokenize(s: str) -> List[str]:
        return [t for t in re.split(r"[^a-zA-Z]+", s.lower()) if t and len(t) > 2]

    target_tokens = set(tokenize(target_job_title))
    title_tokens = set(tokenize(title))
    if not target_tokens:
        return False
    overlap = target_tokens.intersection(title_tokens)
    return len(overlap) >= 1


def categorize_candidate(title: Optional[str], job_title: str) -> str:
    lt = (title or "").lower()
    if any(k in lt for k in RECRUITER_KEYWORDS):
        return "recruiters"
    if any(k in lt for k in MANAGER_KEYWORDS):
        return "managers"
    if looks_like_teammate(title, job_title):
        return "teammates"
    return "other"


def location_matches(candidate: Dict[str, Optional[str]], target_location: str) -> bool:
    if not target_location:
        return True
    target = target_location.lower()

    for key in ("city", "state", "country"):
        val = (candidate.get(key) or "").lower()
        if val and target in val:
            return True

    # Fallback: try result snippet/title
    for key in ("source_title", "source_snippet"):
        val = (candidate.get(key) or "").lower()
        if val and target in val:
            return True

    return False


# --- Core Logic ---

def find_people_core(payload: Dict[str, Any]) -> Dict[str, Any]:
    job_title = (payload.get("job_title") or "").strip()
    company = (payload.get("company") or "").strip()
    location = (payload.get("location") or "").strip()
    roles = payload.get("roles") or []
    max_results = int(payload.get("max_results") or 20)

    if not job_title or not company:
        return {
            "status": "error",
            "error": "job_title and company are required",
        }

    query = build_search_query(company=company, location=location, roles=roles if isinstance(roles, list) else [])

    try:
        results = google_cse_search(query, max_results=max_results)
    except Exception as e:
        return {"status": "error", "error": f"Google CSE failed: {e}"}

    categorized: Dict[str, List[Dict[str, Any]]] = {
        "recruiters": [],
        "managers": [],
        "teammates": [],
        "other": [],
    }
    errors: List[str] = []

    for item in results:
        try:
            candidate = parse_candidate_from_result(item)
            merged = dict(candidate)
            merged["title"] = candidate.get("title_guess")

            # Hunter.io email enrichment (prefer Hunter over Apollo if available)
            first, last = split_name(merged.get("name") or "")
            hunter_email, hunter_domain, hunter_score = hunter_email_finder(first, last, merged.get("company_guess") or company)

            # Location filter
            if not location_matches(merged, location):
                continue

            category = categorize_candidate(merged.get("title"), job_title)
            person_obj = {
                "name": merged.get("name"),
                "title": merged.get("title"),
                "email": hunter_email or merged.get("email"),
                "company": merged.get("company_guess"),
                "location": None,
                "linkedin_url": merged.get("linkedin_url"),
                "source_title": merged.get("source_title"),
                "source_snippet": merged.get("source_snippet"),
            }
            # Include domain used for Hunter if available (non-breaking additional field)
            if hunter_domain:
                person_obj["company_domain"] = hunter_domain
            if hunter_score is not None:
                person_obj["email_score"] = hunter_score
            categorized[category].append(person_obj)
        except Exception as e:
            logger.debug("Item processing failed: %s", e, exc_info=True)
            errors.append(str(e))

    total_count = sum(len(v) for v in categorized.values())
    response = {
        "status": "ok",
        "input": {
            "job_title": job_title,
            "company": company,
            "location": location,
            "roles": roles,
            "max_results": max_results,
        },
        "counts": {
            "total": total_count,
            "recruiters": len(categorized["recruiters"]),
            "managers": len(categorized["managers"]),
            "teammates": len(categorized["teammates"]),
            "other": len(categorized["other"]),
        },
        "results": categorized,
        "errors": errors,
    }

    return response


# --- Flask HTTP Endpoint ---

@app.post("/find-people")
def find_people_http():
    try:
        payload = request.get_json(force=True, silent=False) or {}
    except Exception:
        return jsonify({"status": "error", "error": "Invalid JSON"}), 400

    result = find_people_core(payload)
    status_code = 200 if result.get("status") == "ok" else 400
    return jsonify(result), status_code


# --- Optional MCP Server (stdio) ---

if FastMCP is not None:
    server = FastMCP(
        name="people-finder-mcp",
        instructions=(
            "Find relevant people on LinkedIn via Google Custom Search and enrich emails using Hunter.io. "
            "Returns categorized recruiters, managers, and teammates."
        ),
        tools=[],
    )

    @server.tool(
        name="find_people",
        title="Find people for a role/company/location",
        description=(
            "Searches LinkedIn profiles via Google CSE and enriches emails with Hunter.io. "
            "Environment variables: GOOGLE_API_KEY, SEARCH_ENGINE_ID, HUNTER_API_KEY; optional GEMINI_API_KEY/OPENAI_API_KEY for domain prediction."
        ),
    )
    def find_people_tool(
        job_title: str,
        company: str,
        location: str = "",
        roles: List[str] | None = None,
        max_results: int = 20,
    ) -> Dict[str, Any]:
        payload = {
            "job_title": job_title,
            "company": company,
            "location": location,
            "roles": roles or [],
            "max_results": max_results,
        }
        return find_people_core(payload)


def _main() -> None:
    mode = os.getenv("PEOPLE_FINDER_MODE", "stdio" if FastMCP is not None else "http").lower()
    if mode == "http":
        port = int(os.getenv("PORT", "8081"))
        app.run(host="0.0.0.0", port=port)
    else:
        if FastMCP is None:
            raise RuntimeError("MCP mode requested but 'mcp' package not installed. Set PEOPLE_FINDER_MODE=http to run HTTP server.")
        server.run(transport="stdio")


if __name__ == "__main__":
    _main()


