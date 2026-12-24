# AI-Based Fake News Detection Using NLP — Mini Project

A local educational prototype with a React/Vite frontend and FastAPI backend. It includes:

- Text classification with TF-IDF + Logistic Regression.
- SQLite history of text predictions.
- Image upload with OCR text extraction (requires the Tesseract OCR executable installed on Windows).
- Published fact-check lookup via Google Fact Check Tools API (requires an API key).
- Live public X post search via the official X API (requires an eligible developer account/token).
- Public Google News RSS search for live headlines (news headlines are not social-media posts and are not automatically verified).

## Important limitations

The included seed examples are synthetic and tiny, for testing the application only. The classifier is not reliable for real-world fact-checking until it is trained and evaluated on a well-documented, representative, labelled dataset. Model confidence is not a probability that a claim is true. The image feature extracts text; it does not establish whether an image is manipulated or authentic. A lack of fact-check results does not mean a claim is true.

## Windows / VS Code setup

### Backend

Open a terminal in `backend`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python train_model.py
python -m uvicorn main:app --reload
```

If PowerShell blocks environment activation, use Command Prompt and run `.venv\Scripts\activate.bat` instead. Keep this terminal open. API docs: http://127.0.0.1:8000/docs

### Frontend

Open a second terminal in `frontend`:

```powershell
npm install
npm run dev
```

Open the URL printed by Vite, usually http://localhost:5173.

## Image OCR setup (Windows)

Python packages alone do not install the Tesseract executable. Install Tesseract OCR for Windows from the UB Mannheim distribution or the official Tesseract project instructions:

- https://github.com/UB-Mannheim/tesseract/wiki
- https://github.com/tesseract-ocr/tesseract

After installation, ensure `tesseract.exe` is on PATH. If it is not, add the installation directory to PATH and restart VS Code. You can also configure `pytesseract.pytesseract.tesseract_cmd` in `backend/main.py` to the full path to `tesseract.exe`.

## Optional Google Fact Check Tools API

1. Create/select a project in Google Cloud Console, enable the Fact Check Tools API, and create an API key.
2. In the same PowerShell terminal used to start the backend, set the key (this applies to that terminal session):

```powershell
$env:GOOGLE_FACT_CHECK_API_KEY = "PASTE_YOUR_API_KEY_HERE"
python -m uvicorn main:app --reload
```

Get started and check current requirements in the official documentation: https://developers.google.com/fact-check/tools/api/reference/rest

## Optional live social search with X API

The social search feature uses the official X API recent-post search endpoint. It does not scrape logged-in browser sessions or bypass platform restrictions. You need an X developer account/project with access to the endpoint and a Bearer Token. Access and usage limits depend on X's current developer offering.

```powershell
$env:X_BEARER_TOKEN = "PASTE_YOUR_BEARER_TOKEN_HERE"
python -m uvicorn main:app --reload
```

Official API overview: https://help.x.com/en/rules-and-policies/x-api

Keep API keys private. Do not commit them to GitHub or share them in screenshots. If you close the terminal, set the environment variables again before restarting the backend.

## Deploy to Vercel

Push the repository to GitHub, then import it at https://vercel.com/new. Vercel will use `vercel.json` to build the React frontend and expose the FastAPI app at `/api/*`.

In the Vercel project settings, add optional environment variables:

- `GOOGLE_FACT_CHECK_API_KEY`
- `X_BEARER_TOKEN`

Before deploying, ensure `backend/model.joblib` is present and committed. It is not generated during the Vercel build.

Limitations on Vercel:

- SQLite history is stored on the serverless runtime and can reset between deployments or cold starts. Use a persistent database for production history.
- The Tesseract executable is not included by this repository, so image OCR may be unavailable in serverless deployment.
- Vercel environment variables are required for live fact-check and X features.

## API endpoints

- `GET /health` — backend status and optional integration configuration.
- `POST /predict` — classify text.
- `POST /analyze-image` — OCR an uploaded image and classify extracted text.
- `POST /fact-check` — search published fact-checks (Google API key required).
- `GET /live/social?query=...` — search recent public X posts (X token required); each post has a model estimate when text is long enough.
- `GET /live/news?query=...` — public Google News RSS headlines.
- `GET /history` — recent predictions.
- `DELETE /history` — clear prediction history.
