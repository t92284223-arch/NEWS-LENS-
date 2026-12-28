import os
import sqlite3
import hashlib
from datetime import datetime, timezone
from typing import List
from urllib.parse import quote_plus

import joblib
import requests
import feedparser
from PIL import Image, UnidentifiedImageError
import pytesseract
from fastapi import FastAPI, HTTPException, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.joblib")
DB_PATH = os.getenv(
    "DATABASE_PATH",
    "/tmp/predictions.db" if os.getenv("VERCEL") else os.path.join(HERE, "predictions.db"),
)
MAX_IMAGE_BYTES = 8 * 1024 * 1024

app = FastAPI(
    title="AI Fake News Detection API", version="2.0.0",
    description="Educational prototype: NLP screening, image OCR, fact-check lookup, and permitted public-feed search. Predictions are not proof of truth."
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
)
model = None

class PredictionRequest(BaseModel):
    text: str = Field(min_length=30, max_length=30000, description="News article text")

class QueryRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            label TEXT NOT NULL,
            confidence REAL NOT NULL,
            text_hash TEXT NOT NULL,
            excerpt TEXT NOT NULL
        )""")


def ensure_model():
    global model
    if model is None:
        if os.path.exists(MODEL_PATH):
            model = joblib.load(MODEL_PATH)
        else:
            raise HTTPException(status_code=503, detail="Model not trained. In backend, run: python train_model.py")
    return model


def classify_only(text: str):
    """Classify without writing to prediction history; this is a model estimate, not fact verification."""
    active_model = ensure_model()
    text = (text or "").strip()
    if len(text) < 30:
        return None
    label = str(active_model.predict([text])[0])
    probabilities = active_model.predict_proba([text])[0]
    classes = list(active_model.classes_)
    return {"label": label, "confidence": round(float(probabilities[classes.index(label)]), 4)}


def predict_text(text: str):
    active_model = ensure_model()
    text = text.strip()
    if len(text) < 30:
        raise HTTPException(status_code=422, detail="Please provide at least 30 characters of article text.")
    label = str(active_model.predict([text])[0])
    probabilities = active_model.predict_proba([text])[0]
    classes = list(active_model.classes_)
    confidence = float(probabilities[classes.index(label)])
    vectorizer = active_model.named_steps.get("tfidf")
    classifier = active_model.named_steps.get("classifier")
    explanation: List[dict] = []
    if vectorizer is not None and classifier is not None and hasattr(classifier, "coef_"):
        matrix = vectorizer.transform([text])
        feature_names = vectorizer.get_feature_names_out()
        active = matrix.nonzero()[1]
        coefs = classifier.coef_[0]
        fake_index = classes.index("FAKE") if "FAKE" in classes else 1
        sign = 1 if classes[fake_index] == "FAKE" else -1
        scored = []
        for idx in active:
            contribution = float(matrix[0, idx] * coefs[idx] * sign)
            scored.append((feature_names[idx], contribution))
        scored.sort(key=lambda item: abs(item[1]), reverse=True)
        explanation = [{"term": term, "direction": "FAKE" if score > 0 else "REAL", "weight": round(abs(score), 4)}
                       for term, score in scored[:8]]
    created = datetime.now(timezone.utc).isoformat()
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    with db() as conn:
        cur = conn.execute(
            "INSERT INTO predictions(created_at,label,confidence,text_hash,excerpt) VALUES(?,?,?,?,?)",
            (created, label, confidence, digest, text[:180])
        )
        prediction_id = cur.lastrowid
    return {
        "id": prediction_id, "label": label, "confidence": round(confidence, 4),
        "explanation": explanation, "created_at": created,
        "notice": "Model estimate only; not proof of truth or falsity. Verify claims with reliable sources."
    }


@app.on_event("startup")
def startup():
    global model
    init_db()
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None,
            "x_api_configured": bool(os.getenv("X_BEARER_TOKEN")),
            "google_fact_check_configured": bool(os.getenv("GOOGLE_FACT_CHECK_API_KEY"))}


@app.post("/predict")
def predict(request: PredictionRequest):
    return predict_text(request.text)


@app.post("/analyze-image")
def analyze_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload a JPG, PNG, or other image file.")
    raw = file.file.read(MAX_IMAGE_BYTES + 1)
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image is too large. Maximum size is 8 MB.")
    try:
        from io import BytesIO
        image = Image.open(BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Could not read that image. Try a JPG or PNG screenshot.")
    try:
        extracted = pytesseract.image_to_string(image).strip()
    except pytesseract.pytesseract.TesseractNotFoundError:
        raise HTTPException(status_code=503, detail="OCR engine not installed. Install Tesseract OCR and restart the backend; see README.md.")
    if len(extracted) < 30:
        raise HTTPException(status_code=422, detail="Not enough readable text found in the image. Try a clearer screenshot.")
    result = predict_text(extracted[:30000])
    return {"extracted_text": extracted[:30000], "prediction": result,
            "notice": "OCR reads text from the image; this does not detect image manipulation or prove the claim is true."}


@app.post("/fact-check")
def fact_check(request: QueryRequest):
    api_key = os.getenv("GOOGLE_FACT_CHECK_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="Fact-check lookup is not configured. Set GOOGLE_FACT_CHECK_API_KEY in your environment. See README.md.")
    try:
        response = requests.get(
            "https://factchecktools.googleapis.com/v1alpha1/claims:search",
            params={"query": request.query, "key": api_key, "pageSize": 5, "languageCode": "en"}, timeout=15
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException:
        raise HTTPException(status_code=502, detail="Fact-check service could not be reached right now.")
    claims = []
    for claim in payload.get("claims", []):
        reviews = []
        for review in claim.get("claimReview", []) or []:
            reviews.append({"publisher": (review.get("publisher") or {}).get("name", "Unknown publisher"),
                            "title": review.get("title", "Fact-check review"),
                            "url": review.get("url", ""), "rating": review.get("textualRating", "")})
        claims.append({"text": claim.get("text", ""), "claimant": claim.get("claimant", ""), "reviews": reviews})
    return {"query": request.query, "claims": claims,
            "notice": "These are matching published fact-checks, not a guarantee. No matches means no matching result was found, not that the claim is true."}


@app.get("/live/news")
def live_news(query: str = Query(default="India breaking news", min_length=2, max_length=150)):
    # Public Google News RSS search results; these are news headlines, not social-media posts.
    url = "https://news.google.com/rss/search?q=" + quote_plus(query) + "&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        feed = feedparser.parse(url)
        if getattr(feed, "bozo", False) and not feed.entries:
            raise ValueError("RSS parse error")
        items = []
        for entry in feed.entries[:12]:
            items.append({"title": entry.get("title", "Untitled"), "url": entry.get("link", ""),
                          "published": entry.get("published", ""),
                          "source": (entry.get("source") or {}).get("title", "News source")})
        return {"query": query, "items": items,
                "notice": "Live headlines from a public news RSS search. A headline's presence is not a truth verification."}
    except Exception:
        raise HTTPException(status_code=502, detail="Could not load live news headlines. Check your internet connection and try again.")


@app.get("/live/social")
def live_social(query: str = Query(default="fake news", min_length=2, max_length=150), max_results: int = Query(default=10, ge=10, le=100)):
    token = os.getenv("X_BEARER_TOKEN")
    if not token:
        raise HTTPException(status_code=503, detail="X API is not configured. Add your X developer Bearer Token as X_BEARER_TOKEN. See README.md. No platform scraping is used.")
    try:
        response = requests.get(
            "https://api.x.com/2/tweets/search/recent",
            headers={"Authorization": f"Bearer {token}"},
            params={"query": query + " -is:retweet", "max_results": max_results,
                    "tweet.fields": "created_at,lang,public_metrics"}, timeout=20
        )
        if response.status_code in (401, 403):
            raise HTTPException(status_code=502, detail="X API rejected the token or this endpoint is not enabled for the developer account.")
        response.raise_for_status()
        payload = response.json()
        posts = []
        for item in payload.get("data", []):
            post_text = item.get("text", "")
            posts.append({"id": item.get("id"), "text": post_text, "created_at": item.get("created_at", ""),
                          "url": f"https://x.com/i/web/status/{item.get('id')}" if item.get("id") else "",
                          "metrics": item.get("public_metrics", {}), "model_estimate": classify_only(post_text)})
        return {"query": query, "posts": posts,
                "notice": "Recent public X posts returned by the API. They have not been verified as true or false."}
    except HTTPException:
        raise
    except requests.RequestException:
        raise HTTPException(status_code=502, detail="Could not fetch posts from X. Check API access, quota, and internet connection.")


@app.get("/history")
def history(limit: int = 10):
    limit = max(1, min(limit, 50))
    with db() as conn:
        rows = conn.execute(
            "SELECT id,created_at,label,confidence,text_hash,excerpt FROM predictions ORDER BY id DESC LIMIT ?",
            (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


@app.delete("/history")
def clear_history():
    with db() as conn:
        conn.execute("DELETE FROM predictions")
    return {"cleared": True}


FRONTEND_DIR = os.path.join(HERE, "dist")
if not os.path.isdir(FRONTEND_DIR):
    FRONTEND_DIR = os.path.join(os.path.dirname(HERE), "frontend", "dist")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
