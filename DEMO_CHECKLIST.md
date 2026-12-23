# Demo checklist

## Core text classifier
- [ ] Start backend from `backend`: `python -m uvicorn main:app --reload`
- [ ] Start frontend from `frontend`: `npm run dev`
- [ ] Paste a labelled sample article and run the text model.
- [ ] Show the prediction history.

## Image news
- [ ] Install the Tesseract OCR executable on Windows (see README).
- [ ] Upload a clear screenshot containing at least 30 characters of readable text.
- [ ] Show extracted text and the model's estimated label.

## Published fact-check search
- [ ] Set `GOOGLE_FACT_CHECK_API_KEY` in the backend terminal.
- [ ] Restart backend and search a claim that has already been fact-checked.
- [ ] Open the returned publisher/source link and review its verdict.

## Live social media
- [ ] Set `X_BEARER_TOKEN` in the backend terminal.
- [ ] Restart backend and search a keyword/hashtag.
- [ ] Show recent posts and the classifier estimate per post.

## Live news headlines
- [ ] Search a current topic in the public news RSS panel.
- [ ] Open a source article. Explain that headlines are not automatically verified.

## Explain limitations
- [ ] State that synthetic starter data is only for software smoke tests.
- [ ] State that model confidence is not a verified truth score.
- [ ] Explain that X and Google Fact Check integrations require their own API access/keys.
- [ ] Explain that OCR extracts image text but does not prove image authenticity or detect every manipulation.
