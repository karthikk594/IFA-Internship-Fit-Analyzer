
 
import fitz
import re
import os
import sys
import nltk
import spacy
import uvicorn
from datetime import datetime
from pathlib import Path
from typing import Optional
 
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
 
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
 
# Setup
nltk.download('stopwords', quiet=True)
nlp        = spacy.load("en_core_web_sm")
stop_words = set(stopwords.words('english'))
 
app = FastAPI(title="Internship Fit Analyzer", version="4.0")
 
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
 
# Mount static files
BASE_DIR = Path(__file__).parent
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
 
# Load BERT model once at startup
print("⏳ Loading BERT model …")
bert_model = SentenceTransformer('all-MiniLM-L6-v2')
print("BERT model ready.")
 

# SKILLS LIST

valid_skills = [
    "python","javascript","typescript","java","c","c++","c#","r","go",
    "rust","swift","kotlin","scala","php","ruby","bash","shell","matlab","perl",
    "html","css","react","next.js","vue","angular","svelte","tailwind","bootstrap","jquery",
    "node.js","express","fastapi","flask","django","spring","rest","graphql",
    "api","microservices","grpc",
    "sql","mysql","postgresql","mongodb","sqlite","redis","supabase","firebase",
    "dynamodb","cassandra","elasticsearch",
    "machine learning","deep learning","nlp","natural language processing",
    "computer vision","artificial intelligence","ai","reinforcement learning",
    "supervised learning","unsupervised learning","feature engineering",
    "data science","data analysis","statistics","linear algebra",
    "tensorflow","pytorch","keras","scikit-learn","sklearn","xgboost","lightgbm",
    "catboost","hugging face","transformers","langchain","langgraph","llamaindex",
    "openai","claude","sentence-transformers","spacy","nltk","gensim",
    "numpy","pandas","matplotlib","seaborn","plotly","opencv","pillow",
    "crewai","autogen","pydantic","rag","vector database","pinecone","chromadb",
    "weaviate","faiss","prompt engineering","fine-tuning",
    "git","github","gitlab","docker","kubernetes","aws","azure","gcp",
    "google cloud","heroku","vercel","ci/cd","jenkins","terraform","ansible",
    "linux","ubuntu",
    "n8n","zapier","make","airflow","prefect",
    "tableau","power bi","excel","jupyter","vscode","postman","figma","notion",
]

# ANALYSIS FUNCTIONS

 
def extract_text_from_pdf(file_bytes: bytes) -> str:
    doc  = fitz.open(stream=file_bytes, filetype="pdf")
    text = "".join(page.get_text() for page in doc)
    if not text.strip():
        raise ValueError("PDF is empty or image-only.")
    return text
 
 
def clean_for_tfidf(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return " ".join(w for w in text.split() if w not in stop_words)
 
 
def extract_tech_skills(text: str) -> list:
    text_lower = text.lower()
    return list({
        skill for skill in valid_skills
        if re.search(r'(?<![a-zA-Z0-9])' + re.escape(skill) + r'(?![a-zA-Z0-9])', text_lower)
    })
 
 
def match_skills_bert(resume_skills, job_skills, threshold=0.75):
    if not job_skills:  return [], []
    if not resume_skills: return [], list(job_skills)
    all_skills = list(set(resume_skills + job_skills))
    encoded    = bert_model.encode(all_skills, batch_size=32, show_progress_bar=False)
    embeddings = {s: e for s, e in zip(all_skills, encoded)}
    matched, missing = [], []
    for js in job_skills:
        best = max(
            cosine_similarity([embeddings[js]], [embeddings[rs]])[0][0]
            for rs in resume_skills
        )
        (matched if best >= threshold else missing).append(js)
    return list(set(matched)), list(set(missing))
 
 
# Contact & Profile Detection
_EMAIL_RE    = re.compile(r'\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b')
_PHONE_RE    = re.compile(r'(\+?\d{1,3}[\s\-\.]?)?(\(?\d{2,4}\)?[\s\-\.]?)\d{3,4}[\s\-\.]?\d{4}')
_LINKEDIN_URL_RE  = re.compile(r'(?:https?://)?(?:www\.)?linkedin\.com/in/([a-zA-Z0-9\-_%\.]+)', re.I)
_LINKEDIN_TEXT_RE = re.compile(r'linkedin\s*[:\-–]\s*([a-zA-Z0-9\-_%\.@/]+)', re.I)
_GITHUB_URL_RE    = re.compile(r'(?:https?://)?(?:www\.)?github\.com/([a-zA-Z0-9\-_%\.]+)', re.I)
_GITHUB_TEXT_RE   = re.compile(r'github\s*[:\-–]\s*([a-zA-Z0-9\-_%\.@/]+)', re.I)
_GIT_KW_RE        = re.compile(r'\b(git\s+(?:commit|push|pull|clone|branch|merge|flow)|version\s+control|used\s+git|git\b)', re.I)
_PORTFOLIO_RE     = re.compile(r'(?:https?://)?(?:www\.)?(?!linkedin|github|gmail|yahoo|hotmail|outlook)([a-zA-Z0-9\-]+\.[a-zA-Z]{2,}(?:/[^\s]*)?)', re.I)
_FREE_DOMAINS     = {'gmail.com','yahoo.com','hotmail.com','outlook.com','rediffmail.com','icloud.com'}
_LOC_KW = ["india","usa","uk","canada","australia","germany","hyderabad","bangalore",
           "bengaluru","mumbai","delhi","chennai","pune","kolkata","new york",
           "san francisco","london","remote","telangana","andhra"]
_EDU_KW = ["b.tech","btech","b.e","bachelor","b.sc","bsc","m.tech","mtech","m.sc",
           "msc","master","mba","phd","ph.d","diploma","undergraduate","postgraduate",
           "engineering","university","college","institute"]
 
 
def extract_contact_details(text: str) -> dict:
    lower   = text.lower()
    details = {}
 
    # Name
    doc_top = nlp(text[:800])
    persons = [e.text.strip() for e in doc_top.ents if e.label_ == "PERSON"]
    details["name"] = {"found": bool(persons), "value": persons[0] if persons else None,
                       "status": "found" if persons else "missing"}
 
    # Email
    emails = _EMAIL_RE.findall(text)
    if emails:
        domain = emails[0].split('@')[-1].lower()
        kind   = "free" if domain in _FREE_DOMAINS else "professional"
        details["email"] = {"found": True, "value": emails[0],
                            "note": f"{kind} email", "status": "found"}
    else:
        details["email"] = {"found": False, "value": None, "status": "missing"}
 
    # Phone
    ph = _PHONE_RE.search(text)
    details["phone"] = {"found": bool(ph), "value": ph.group().strip() if ph else None,
                        "status": "found" if ph else "missing"}
 
    # LinkedIn
    li_url  = _LINKEDIN_URL_RE.search(text)
    li_text = _LINKEDIN_TEXT_RE.search(text)
    if li_url:
        u = li_url.group(1).rstrip('/')
        details["linkedin"] = {"found": True, "value": f"https://linkedin.com/in/{u}",
                               "status": "found"}
    elif li_text:
        details["linkedin"] = {"found": True, "value": li_text.group(1).strip(),
                               "status": "partial", "note": "add full URL"}
    elif "linkedin" in lower:
        details["linkedin"] = {"found": True, "value": "mentioned",
                               "status": "partial", "note": "no URL found"}
    else:
        details["linkedin"] = {"found": False, "value": None, "status": "missing"}
 
    # GitHub
    gh_url  = _GITHUB_URL_RE.search(text)
    gh_text = _GITHUB_TEXT_RE.search(text)
    if gh_url:
        u = gh_url.group(1).rstrip('/')
        details["github"] = {"found": True, "value": f"https://github.com/{u}",
                             "status": "found"}
    elif gh_text:
        details["github"] = {"found": True, "value": gh_text.group(1).strip(),
                             "status": "partial", "note": "add full URL"}
    elif "github" in lower:
        details["github"] = {"found": True, "value": "mentioned",
                             "status": "partial", "note": "no URL found"}
    else:
        details["github"] = {"found": False, "value": None, "status": "missing"}
 
    # Git
    git_m = _GIT_KW_RE.search(text)
    has_git = bool(git_m) or "git" in lower
    details["git"] = {"found": has_git,
                      "value": git_m.group().strip() if git_m else ("mentioned" if has_git else None),
                      "status": "found" if has_git else "missing"}
 
    # Portfolio
    portfolio = []
    for m in _PORTFOLIO_RE.finditer(text):
        url = m.group(0).strip()
        if not any(x in url.lower() for x in ['linkedin','github','@','gmail','yahoo','hotmail','outlook']):
            if '.' in url and len(url) > 5:
                portfolio.append(url)
    details["portfolio"] = {"found": bool(portfolio), "value": portfolio[0] if portfolio else None,
                            "status": "found" if portfolio else "optional"}
 
    # Location
    loc = next((kw for kw in _LOC_KW if kw in lower), None)
    details["location"] = {"found": bool(loc), "value": loc.title() if loc else None,
                           "status": "found" if loc else "missing"}
 
    # Education
    edu = any(kw in lower for kw in _EDU_KW)
    details["education"] = {"found": edu, "value": "Detected" if edu else None,
                            "status": "found" if edu else "missing"}
    return details
 
 
def compute_details_score(details: dict) -> float:
    weights = {"name":2,"email":2,"phone":2,"linkedin":2,"github":2,
               "git":1,"portfolio":1,"location":1,"education":2}
    total  = sum(weights.values())
    earned = sum(w for f, w in weights.items() if details.get(f, {}).get("found", False))
    return earned / total
 
 
# Experience 
_YEAR_RANGE_RE = re.compile(
    r'(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)?\.?\s*(20\d{2}|19\d{2})'
    r'\s*[-–—to]+\s*(?:(20\d{2}|19\d{2})|present|current|now)', re.I)
_DURATION_RE   = re.compile(r'(\d+)\s*(year|yr|month|mo)s?', re.I)
 
 
def extract_experience(text: str) -> dict:
    lower, total, entries = text.lower(), 0, []
    for m in _YEAR_RANGE_RE.finditer(text):
        s = int(m.group(1))
        e_s = (m.group(2) or "").strip().lower()
        e = datetime.now().year if e_s in ("","present","current","now") else int(e_s)
        mo = max(0, (e - s) * 12)
        if mo > 0:
            total += mo
            entries.append(m.group().strip())
    for m in _DURATION_RE.finditer(text):
        v, u = int(m.group(1)), m.group(2).lower()
        total += v * 12 if u in ('year','yr') else v
    return {
        "total_months":   min(total, 120),
        "entries":        list(set(entries)),
        "has_internship": bool(re.search(r'\binternship\b', lower)),
        "has_projects":   bool(re.search(r'\bproject(s)?\b', lower)),
    }
 
 
def experience_score(months, has_intern, has_projects) -> float:
    base = {0: 0.5}.get(months) or (
        1.0 if months <= 6 else 0.85 if months <= 18 else 0.6 if months <= 36 else 0.3
    )
    if has_projects: base = min(1.0, base + 0.10)
    if has_intern:   base = min(1.0, base + 0.05)
    return base
 
 
def experience_label(months: int) -> str:
    if months == 0:    return "Fresher"
    if months <= 6:    return "Entry-level (≤6 mo)"
    if months <= 18:   return "Junior (6–18 mo)"
    if months <= 36:   return "Mid-level (1.5–3 yr)"
    return                    "Experienced (3+ yr)"
 
 
# ROUTES

 
@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    html_path = BASE_DIR / "templates" / "index.html"
    return HTMLResponse(html_path.read_text())
 
 
@app.post("/analyze")
async def analyze(
    resume: UploadFile = File(...),
    job_description: str = Form(...),
):
    if not resume.filename.endswith(".pdf"):
        raise HTTPException(400, "Only PDF resumes are supported.")
    if not job_description.strip():
        raise HTTPException(400, "Job description cannot be empty.")
 
    # Extract text
    pdf_bytes   = await resume.read()
    try:
        resume_text = extract_text_from_pdf(pdf_bytes)
    except Exception as e:
        raise HTTPException(422, str(e))
 
    # Contact details
    details      = extract_contact_details(resume_text)
    detail_score = compute_details_score(details)
 
    # Experience
    exp    = extract_experience(resume_text)
    exp_sc = experience_score(exp["total_months"], exp["has_internship"], exp["has_projects"])
 
    # TF-IDF
    tfidf_matrix = TfidfVectorizer().fit_transform(
        [clean_for_tfidf(resume_text), clean_for_tfidf(job_description)]
    )
    tfidf_sc = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
 
    # BERT
    bert_sc = float(cosine_similarity(
        bert_model.encode([resume_text]),
        bert_model.encode([job_description])
    )[0][0])
 
    # Skills
    resume_skills        = extract_tech_skills(resume_text)
    job_skills           = extract_tech_skills(job_description)
    matched, missing     = match_skills_bert(resume_skills, job_skills)
    skill_ratio          = len(matched) / len(job_skills) if job_skills else 0.0
 
    # Final score
    final = round((
        0.42 * bert_sc     +
        0.28 * skill_ratio +
        0.10 * tfidf_sc    +
        0.12 * exp_sc      +
        0.08 * detail_score
    ) * 100, 2)
 
    verdict = (
        "Excellent Fit" if final >= 80 else
        "Good Fit"      if final >= 65 else
        "Moderate Fit"  if final >= 50 else
        "Low Fit"
    )
 
    # Build suggestions
    suggestions = []
    if not details.get("linkedin", {}).get("found"):
        suggestions.append("Add your LinkedIn profile URL")
    elif details.get("linkedin", {}).get("status") == "partial":
        suggestions.append("Replace LinkedIn text mention with full URL")
    if not details.get("github", {}).get("found"):
        suggestions.append("Add your GitHub profile URL")
    elif details.get("github", {}).get("status") == "partial":
        suggestions.append("Replace GitHub text mention with full URL")
    if not details.get("git", {}).get("found"):
        suggestions.append("Mention Git in your Skills or Experience section")
    if not details.get("email", {}).get("found"):
        suggestions.append("Add a contact email address")
    if not details.get("phone", {}).get("found"):
        suggestions.append("Add a contact phone number")
    for sk in sorted(missing):
        suggestions.append(f"Learn & add skill: {sk}")
    if not exp["has_projects"]:
        suggestions.append("Add a Projects section — critical for freshers")
    if detail_score < 0.8:
        suggestions.append("Complete missing profile fields to improve visibility")
 
    yrs = exp["total_months"] // 12
    mos = exp["total_months"] % 12
 
    return JSONResponse({
        "final_score":   final,
        "verdict":       verdict,
        "scores": {
            "bert":        round(bert_sc * 100, 1),
            "skill_match": round(skill_ratio * 100, 1),
            "tfidf":       round(tfidf_sc * 100, 1),
            "experience":  round(exp_sc * 100, 1),
            "profile":     round(detail_score * 100, 1),
        },
        "contact": details,
        "experience": {
            "total_months":   exp["total_months"],
            "years":          yrs,
            "months":         mos,
            "label":          experience_label(exp["total_months"]),
            "has_internship": exp["has_internship"],
            "has_projects":   exp["has_projects"],
            "entries":        exp["entries"],
        },
        "skills": {
            "resume":   sorted(resume_skills),
            "required": sorted(job_skills),
            "matched":  sorted(matched),
            "missing":  sorted(missing),
            "match_rate": round(skill_ratio * 100, 1),
        },
        "suggestions": suggestions,
    })
 
 
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)