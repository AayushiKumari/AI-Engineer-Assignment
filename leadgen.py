import os
import csv
import json
import time
import warnings
from pathlib import Path
from urllib.parse import urlparse
from typing import Optional


import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

# ---------- Quiet noisy urllib3 SSL warning on macOS LibreSSL ----------
warnings.filterwarnings("ignore", category=UserWarning)
try:
    from urllib3.exceptions import NotOpenSSLWarning  # type: ignore
    warnings.filterwarnings("ignore", category=NotOpenSSLWarning)
except Exception:
    pass

# ---------- Load .env ----------
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")          # Google AI Studio
GROQ_API_KEY   = os.getenv("GROQ_API_KEY")            # groq.com
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")  # openrouter.ai
APOLLO_API_KEY = os.getenv("APOLLO_API_KEY")

# ---------- Config ----------
DEFAULT_INDUSTRY = os.getenv("INDUSTRY", "software")
DEFAULT_SIZE     = os.getenv("SIZE_RANGE", "51-200")
DEFAULT_LOCATION = os.getenv("LOCATION", "India")
MAX_RESULTS      = int(os.getenv("MAX_RESULTS", "6"))
OUTPUT_CSV       = os.getenv("OUTPUT_CSV", "leads.csv")
TIMEOUT_SEC      = 10


print(DEFAULT_INDUSTRY)
# ---------- Utils ----------
def normalize_url(u: Optional[str]) -> Optional[str]:
    if not u:
        return None
    p = urlparse(u)
    if not p.scheme:
        return "https://" + u
    return u

def http_get(url: str) -> str:
    r = requests.get(
        url,
        timeout=TIMEOUT_SEC,
        headers={
            "User-Agent": "Mozilla/5.0 (LeadGenDemo; +https://example.com)",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        },
    )
    r.raise_for_status()
    return r.text

# ---------- Lead Source (Apollo or Mock) ----------
def mock_leads():
    return [
        {"name": "TechNova Solutions", "website": "https://www.technova.in", "employees": 120},
        {"name": "GreenWorks Manufacturing", "website": "https://www.greenworks.com", "employees": 80},
        {"name": "RetailEdge Pvt Ltd", "website": "https://www.retailedge.co", "employees": 200},
        {"name": "FinServe Analytics", "website": "https://www.finserve.ai", "employees": 150},
        {"name": "MediCare Systems", "website": "https://www.medicarehealth.in", "employees": 90},
        {"name": "UrbanCart Retail", "website": "https://www.urbancart.in", "employees": 60},
    ][:MAX_RESULTS]

def get_leads(industry=DEFAULT_INDUSTRY, size=DEFAULT_SIZE, location=DEFAULT_LOCATION, max_results=MAX_RESULTS):
    if not APOLLO_API_KEY:
        print("Apollo key missing → using mock leads")
        return mock_leads()
    try:
        # Apollo org search (commonly used pattern)
        url = "https://api.apollo.io/api/v1/organizations/search"
        headers = {"X-Api-Key": APOLLO_API_KEY, "Content-Type": "application/json"}
        payload = {
            "page": 1,
            "per_page": max_results,
            "q_organization_industry_tag_names": [industry],
            "q_organization_num_employees_ranges": [size],   # "1-10","11-50","51-200","201-500",...
            # "q_organization_locations": [location],        # optional (often not required)
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=TIMEOUT_SEC)
        if resp.status_code != 200:
            # Often HTML/text if unauthorized or plan limit: fallback
            print(f"Apollo API {resp.status_code}: {resp.text[:150]} ... → using mock leads")
            return mock_leads()
        data = resp.json()
        orgs = data.get("organizations", [])
        leads = []
        for o in orgs:
            website = (o.get("website_url") or o.get("primary_domain") or "").strip()
            leads.append({
                "name": o.get("name"),
                "website": website if website else "",
                "employees": o.get("estimated_num_employees") or o.get("num_employees") or "",
            })
        return leads or mock_leads()
    except Exception as e:
        print("Apollo API error, using mock data:", e)
        return mock_leads()

# ---------- Scraper ----------
def scrape_website(url: Optional[str]) -> list[str]:
    insights: list[str] = []
    try:
        url = normalize_url(url)
        if not url:
            return ["No website listed"]
        html = http_get(url)
        soup = BeautifulSoup(html, "html.parser")

        title = soup.title.string.strip() if soup.title and soup.title.string else None
        if title:
            insights.append(f"Title: {title}")

        # 'About' signals
        about = soup.find(lambda tag: tag.name in ["section","div","main"] and "about" in (f"{tag.get('id','')} {tag.get('class','')}".lower()))
        if about:
            texts = [t.get_text(" ", strip=True) for t in about.find_all(["p","li"]) if t.get_text(strip=True)]
            if texts:
                insights.extend(texts[:2])

        # Generic paragraphs if still short
        if len(insights) < 3:
            paras = [p.get_text(" ", strip=True) for p in soup.find_all("p") if len(p.get_text(strip=True)) > 50]
            for p in paras:
                if len(insights) >= 3:
                    break
                insights.append(p)

        if not insights:
            insights = ["Could not extract visible content"]
    except Exception:
        insights = ["Could not scrape site"]
    return insights[:3]

# ---------- Simple Lead Scoring ----------
KEYWORDS = {
    "cloud": 3, "saas": 3, "ai": 3, "analytics": 2, "ml": 2,
    "retail": 2, "manufacturing": 2, "erp": 2, "health": 1, "finance": 1
}

def score_insights(insights: list[str]) -> int:
    text = " ".join(insights).lower()
    score = 0
    for k, w in KEYWORDS.items():
        if k in text:
            score += w
    return score

# ---------- AI Providers (cascade with fallbacks) ----------
def ai_with_openai(prompt: str) -> Optional[str]:
    if not OPENAI_API_KEY:
        return None
    try:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}
        body = {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.5,
        }
        r = requests.post(url, headers=headers, json=body, timeout=TIMEOUT_SEC)
        if r.status_code != 200:
            # On 401/429/other, return None so we can fallback
            return None
        data = r.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception:
        return None

def ai_with_gemini(prompt: str) -> Optional[str]:
    if not GEMINI_API_KEY:
        return None
    try:
        # Gemini 1.5 Flash text endpoint via REST
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={GEMINI_API_KEY}"
        body = {"contents": [{"parts": [{"text": prompt}]}]}
        r = requests.post(url, json=body, timeout=TIMEOUT_SEC)
        if r.status_code != 200:
            return None
        data = r.json()
        out = data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text")
        return out.strip() if out else None
    except Exception:
        return None

def ai_with_groq(prompt: str) -> Optional[str]:
    if not GROQ_API_KEY:
        return None
    try:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
        body = {
            "model": "llama-3.1-8b-instant",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.5,
        }
        r = requests.post(url, headers=headers, json=body, timeout=TIMEOUT_SEC)
        if r.status_code != 200:
            return None
        data = r.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception:
        return None

def ai_with_openrouter(prompt: str) -> Optional[str]:
    if not OPENROUTER_API_KEY:
        return None
    try:
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        }
        body = {
            "model": "meta-llama/llama-3.1-8b-instruct:free",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.6,
        }
        r = requests.post(url, headers=headers, json=body, timeout=TIMEOUT_SEC)
        if r.status_code != 200:
            return None
        data = r.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception:
        return None

def template_message(company: dict, insights: list[str]) -> str:
    # Offline fallback (no AI)
    top = ", ".join([i.replace("Title:", "").strip() for i in insights if i][:2]) or "your recent focus areas"
    emp = company.get("employees", "")
    return (
        f"Hi {company['name']} team,\n"
        f"We reviewed your website and noted {top}. For a {emp}-employee setup, our clients see strong results "
        f"with reliable workstations for teams, a compact on-prem server, and fast NAS storage for backups.\n"
        f"Happy to share a tailored config and pricing aligned to your workflows this week."
    )

def generate_message(company: dict, insights: list[str]) -> str:
    prompt = f"""
You are a B2B sales rep for a computer hardware store.
Write a short personalized outreach (3–5 lines), professional but friendly.

Company: {company.get('name')}
Website: {company.get('website')}
Employees: {company.get('employees')}
Insights: {" | ".join(insights)}

Make 1 concrete suggestion (servers / storage / workstations) tied to the insights.
Avoid buzzwords, keep it crisp.
"""
    # Provider cascade
    for fn in (ai_with_openai, ai_with_gemini, ai_with_groq, ai_with_openrouter):
        out = fn(prompt)
        if out:
            return out
    # Final fallback
    return template_message(company, insights)

# ---------- Save ----------
def save_results(leads, filename=OUTPUT_CSV):
    with open(filename, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Company", "Website", "Employees", "Score", "Insights", "Message"])
        for L in leads:
            w.writerow([
                L.get("name",""),
                L.get("website",""),
                L.get("employees",""),
                L.get("score",""),
                " | ".join(L.get("insights",[])),
                L.get("message","").replace("\n"," "),
            ])
    print(f"\n✅ Results saved to {filename}")

# ---------- Main ----------
if __name__ == "__main__":
    print("🔍 Fetching leads...")
    leads = get_leads()

    enriched = []
    for c in leads:
        name = c.get("name","")
        print(f"\n➡️ Processing {name}...")
        insights = scrape_website(c.get("website",""))
        score = score_insights(insights)
        message = generate_message(c, insights)

        c["insights"] = insights
        c["score"] = score
        c["message"] = message
        print("Message:", message.split("\n")[0][:140] + ("..." if len(message) > 140 else ""))  # preview
        enriched.append(c)

    # Sort by score (bonus)
    enriched.sort(key=lambda x: x.get("score",0), reverse=True)
    save_results(enriched)
    print("\n🎉 Lead generation complete. Check console + CSV.")
