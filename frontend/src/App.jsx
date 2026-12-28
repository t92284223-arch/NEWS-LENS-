import React, { useEffect, useState } from "react";

const API = import.meta.env.VITE_API_URL || (import.meta.env.PROD ? "" : "/api");
const sample = "The local council published its meeting agenda and announced that engineers will inspect the bridge before it reopens to traffic.";

export default function App() {
  const [article, setArticle] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [apiStatus, setApiStatus] = useState("checking");
  const [imageFile, setImageFile] = useState(null);
  const [imageResult, setImageResult] = useState(null);
  const [imageLoading, setImageLoading] = useState(false);
  const [factQuery, setFactQuery] = useState("");
  const [factResults, setFactResults] = useState(null);
  const [socialQuery, setSocialQuery] = useState("breaking news");
  const [socialPosts, setSocialPosts] = useState(null);
  const [newsQuery, setNewsQuery] = useState("India breaking news");
  const [newsItems, setNewsItems] = useState(null);
  const [toolError, setToolError] = useState("");
  const [toolLoading, setToolLoading] = useState(false);

  async function loadHistory() {
    try {
      const r = await fetch(`${API}/history?limit=8`);
      if (r.ok) setHistory(await r.json());
    } catch {}
  }

  useEffect(() => {
    fetch(`${API}/health`).then(r => r.json()).then(d => setApiStatus(d.model_loaded ? "ready" : "train model"))
      .catch(() => setApiStatus("offline"));
    loadHistory();
  }, []);

  async function analyze(e) {
    e.preventDefault();
    setError(""); setResult(null);
    if (article.trim().length < 30) {
      setError("Please enter an article of at least 30 characters.");
      return;
    }
    setLoading(true);
    try {
      const response = await fetch(`${API}/predict`, {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({text: article.trim()})
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Could not analyze this text.");
      setResult(data);
      await loadHistory();
    } catch (err) {
      setError(err.message || "Could not connect to the API. Start the backend and train the model first.");
    } finally { setLoading(false); }
  }

  async function analyzeImage(e) {
    e.preventDefault(); setToolError(""); setImageResult(null);
    if (!imageFile) { setToolError("Choose an image file first."); return; }
    const form = new FormData(); form.append("file", imageFile);
    setImageLoading(true);
    try {
      const response = await fetch(`${API}/analyze-image`, {method: "POST", body: form});
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Image analysis failed.");
      setImageResult(data);
      await loadHistory();
    } catch (err) { setToolError(err.message || "Could not analyze image."); }
    finally { setImageLoading(false); }
  }

  async function runFactCheck(e) {
    e.preventDefault(); setToolError(""); setFactResults(null);
    if (!factQuery.trim()) { setToolError("Enter a claim to search for published fact-checks."); return; }
    setToolLoading(true);
    try {
      const response = await fetch(`${API}/fact-check`, {method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({query: factQuery.trim()})});
      const data = await response.json(); if (!response.ok) throw new Error(data.detail || "Fact-check lookup failed.");
      setFactResults(data);
    } catch (err) { setToolError(err.message || "Fact-check lookup failed."); }
    finally { setToolLoading(false); }
  }

  async function loadSocial(e) {
    if (e) e.preventDefault(); setToolError(""); setSocialPosts(null); setToolLoading(true);
    try {
      const response = await fetch(`${API}/live/social?query=${encodeURIComponent(socialQuery)}&max_results=10`);
      const data = await response.json(); if (!response.ok) throw new Error(data.detail || "Social search failed.");
      setSocialPosts(data);
    } catch (err) { setToolError(err.message || "Social search failed."); }
    finally { setToolLoading(false); }
  }

  async function loadNews(e) {
    if (e) e.preventDefault(); setToolError(""); setNewsItems(null); setToolLoading(true);
    try {
      const response = await fetch(`${API}/live/news?query=${encodeURIComponent(newsQuery)}`);
      const data = await response.json(); if (!response.ok) throw new Error(data.detail || "News feed failed.");
      setNewsItems(data);
    } catch (err) { setToolError(err.message || "News feed failed."); }
    finally { setToolLoading(false); }
  }

  async function clearHistory() {
    try { await fetch(`${API}/history`, {method: "DELETE"}); setHistory([]); }
    catch { setError("Could not clear history. Check the backend connection."); }
  }

  const confidence = result ? Math.round(result.confidence * 100) : 0;

  return <main className="shell">
    <header className="topbar">
      <div className="brand"><div className="logo">N</div><div><b>NewsLens</b><span>AI • NLP • Credibility screening</span></div></div>
      <div className={`status ${apiStatus}`}><i /> API {apiStatus}</div>
    </header>

    <section className="hero">
      <div className="eyebrow">MINI PROJECT · NATURAL LANGUAGE PROCESSING</div>
      <h1>Pause. Check.<br/><em>Think critically.</em></h1>
      <p>Analyze the language of a news article using a TF-IDF and machine-learning model. Review the result and the words that influenced it.</p>
    </section>

    <section className="layout">
      <form className="panel input-panel" onSubmit={analyze}>
        <div className="panel-heading"><div><span className="step">01</span><h2>Analyze an article</h2></div><span className="small-label">TEXT INPUT</span></div>
        <label htmlFor="article">Paste news content</label>
        <textarea id="article" value={article} onChange={e => setArticle(e.target.value)} placeholder="Paste the headline and article text here…" maxLength={30000}/>
        <div className="input-meta"><span>{article.length.toLocaleString()} / 30,000 characters</span><button type="button" className="text-btn" onClick={() => setArticle(sample)}>Load sample</button></div>
        {error && <div className="error">{error}</div>}
        <button className="primary" type="submit" disabled={loading}>{loading ? "Analyzing…" : "Analyze credibility"} <span>↗</span></button>
        <p className="micro">English text only · 30 character minimum · Do not submit private information</p>
      </form>

      <section className="panel result-panel">
        <div className="panel-heading"><div><span className="step">02</span><h2>Analysis result</h2></div><span className="small-label">MODEL OUTPUT</span></div>
        {!result ? <div className="empty"><div className="scan-icon">⌕</div><h3>Waiting for analysis</h3><p>Your classification, confidence estimate and influential terms will appear here.</p></div> :
          <div className="result-content">
            <div className={`verdict ${result.label === "FAKE" ? "fake" : "real"}`}><span className="verdict-dot"/><div><small>MODEL CLASSIFICATION</small><h3>{result.label === "FAKE" ? "Potentially misleading" : "Likely real"}</h3></div><span className="verdict-word">{result.label}</span></div>
            <div className="confidence-row"><span>Model confidence</span><b>{confidence}%</b></div>
            <div className="meter"><div style={{width: `${confidence}%`}}/></div>
            <p className="micro">Confidence is the model's estimated probability for its selected class, not a verified truth score.</p>
            <div className="explain-title"><h3>Influential words</h3><span>Linear model explanation</span></div>
            {result.explanation?.length ? <div className="terms">{result.explanation.map((item, i) =>
              <div className="term" key={`${item.term}-${i}`}><span>{item.term}</span><small className={item.direction === "FAKE" ? "fake-text" : "real-text"}>{item.direction}</small></div>
            )}</div> : <p className="micro">No influential terms were available for this result.</p>}
            <div className="notice">⚠ {result.notice}</div>
          </div>
        }
      </section>
    </section>

    <section className="tools-grid">
      <form className="panel tool-panel" onSubmit={analyzeImage}>
        <div className="panel-heading"><div><span className="step">04</span><h2>Check image-based news</h2></div><span className="small-label">OCR + NLP</span></div>
        <p className="tool-description">Upload a screenshot or news poster. OCR extracts visible text and sends it to the text classifier.</p>
        <label htmlFor="news-image">News image (JPG or PNG, max 8 MB)</label>
        <input id="news-image" className="file-input" type="file" accept="image/*" onChange={e => {setImageFile(e.target.files?.[0] || null); setImageResult(null);}} />
        <button className="primary" type="submit" disabled={imageLoading}>{imageLoading ? "Reading image…" : "Analyze image"} <span>↗</span></button>
        {imageResult && <div className="tool-result"><b>Extracted text</b><p>{imageResult.extracted_text}</p><div className={`mini-verdict ${imageResult.prediction.label.toLowerCase()}`}>{imageResult.prediction.label} · {Math.round(imageResult.prediction.confidence*100)}% model confidence</div><small>{imageResult.notice}</small></div>}
      </form>

      <form className="panel tool-panel" onSubmit={runFactCheck}>
        <div className="panel-heading"><div><span className="step">05</span><h2>Search fact-checks</h2></div><span className="small-label">CLAIM LOOKUP</span></div>
        <p className="tool-description">Search published fact-check reviews for a claim. Requires a Google Fact Check Tools API key in the backend environment.</p>
        <label htmlFor="fact-query">Claim or headline</label>
        <input id="fact-query" value={factQuery} onChange={e => setFactQuery(e.target.value)} placeholder="e.g. claim about a government scheme" />
        <button className="primary" type="submit" disabled={toolLoading}>{toolLoading ? "Searching…" : "Search fact-checks"} <span>↗</span></button>
        {factResults && <div className="tool-result"><b>Published reviews found: {factResults.claims.length}</b>{factResults.claims.length ? factResults.claims.map((claim,i) => <div className="feed-item" key={i}><p>{claim.text}</p>{claim.reviews.map((review,j)=><div key={j}><strong>{review.rating || "Review"}</strong> — {review.publisher}: {review.title}<br/>{review.url && <a href={review.url} target="_blank" rel="noreferrer">Open fact-check ↗</a>}</div>)}</div>) : <p>No matching published reviews found. This does not mean the claim is true.</p>}<small>{factResults.notice}</small></div>}
      </form>

      <form className="panel tool-panel" onSubmit={loadSocial}>
        <div className="panel-heading"><div><span className="step">06</span><h2>Live social posts</h2></div><span className="small-label">X API</span></div>
        <p className="tool-description">Search recent public X posts using the official API. Requires an eligible developer account and a Bearer Token.</p>
        <label htmlFor="social-query">Keywords or hashtag</label>
        <input id="social-query" value={socialQuery} onChange={e => setSocialQuery(e.target.value)} placeholder="e.g. #breakingnews" />
        <button className="primary" type="submit" disabled={toolLoading}>{toolLoading ? "Loading…" : "Fetch recent posts"} <span>↗</span></button>
        {socialPosts && <div className="tool-result"><b>Recent posts: {socialPosts.posts.length}</b>{socialPosts.posts.map(post=><div className="feed-item" key={post.id}><p>{post.text}</p>{post.model_estimate && <div className={`mini-verdict ${post.model_estimate.label.toLowerCase()}`}>Model estimate: {post.model_estimate.label} · {Math.round(post.model_estimate.confidence*100)}%</div>}<small>{post.created_at}</small><br/><a href={post.url} target="_blank" rel="noreferrer">Open post ↗</a></div>)}<small>{socialPosts.notice}</small></div>}
      </form>

      <form className="panel tool-panel" onSubmit={loadNews}>
        <div className="panel-heading"><div><span className="step">07</span><h2>Live news headlines</h2></div><span className="small-label">PUBLIC RSS</span></div>
        <p className="tool-description">Load current headlines from a public news RSS search. This is a news feed, not a social-media feed or truth verdict.</p>
        <label htmlFor="news-query">Topic to search</label>
        <input id="news-query" value={newsQuery} onChange={e => setNewsQuery(e.target.value)} placeholder="e.g. India elections" />
        <button className="primary" type="submit" disabled={toolLoading}>{toolLoading ? "Loading…" : "Load live headlines"} <span>↗</span></button>
        {newsItems && <div className="tool-result"><b>Headlines: {newsItems.items.length}</b>{newsItems.items.map((item,i)=><div className="feed-item" key={item.url || i}><a href={item.url} target="_blank" rel="noreferrer">{item.title} ↗</a><small>{item.source} · {item.published}</small></div>)}<small>{newsItems.notice}</small></div>}
      </form>
      {toolError && <div className="error tool-error">{toolError}</div>}
    </section>

    <section className="panel history-panel">
      <div className="panel-heading"><div><span className="step">03</span><h2>Recent analyses</h2></div><button className="text-btn" onClick={clearHistory}>Clear history</button></div>
      {!history.length ? <p className="history-empty">No saved analyses yet. Run your first prediction above.</p> :
        <div className="history-list">{history.map(item => <div className="history-item" key={item.id}>
          <div className={`history-badge ${item.label.toLowerCase()}`}>{item.label}</div>
          <div className="history-excerpt">{item.excerpt}</div>
          <div className="history-confidence">{Math.round(item.confidence * 100)}%</div>
          <time>{new Date(item.created_at).toLocaleString()}</time>
        </div>)}</div>}
    </section>

    <footer><span>NewsLens · Academic prototype</span><span>Language patterns are not fact verification.</span></footer>
  </main>;
}
