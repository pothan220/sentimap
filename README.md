# Keyword Analysis Tool

A Streamlit application that extracts top keywords from an academic PDF, computes semantic similarity and intra-document co-occurrence, and visualises relationships as an interactive network graph.

## Features

- **PDF Upload & Text Extraction** — up to 20 MB; chunked processing for large documents
- **SpaCy Tokenisation** — lemmatisation, stopword removal, non-alphabetic filtering
- **TF-IDF Keyword Extraction** — configurable top-percentage slider
- **Sentence-BERT Semantic Similarity** — cosine similarity matrix for all keyword pairs
- **KMeans Clustering** — colour-coded clusters on the graph
- **NetworkX Centrality Metrics** — degree, betweenness, closeness
- **Intra-Document Co-occurrence** — sliding-window co-occurrence matrix
- **Interactive PyVis Graph** — hover tooltips, zoom, drag
- **Google OAuth Login** — secure authentication, session cookies
- **MongoDB History** — save, view, and delete past analyses

## Quick start (local)

### 1. Prerequisites

- Python 3.10 (SpaCy 3.x requires ≤ 3.10)
- A MongoDB Atlas cluster (free tier works)
- A Google Cloud project with OAuth 2.0 credentials

### 2. Clone & install

```bash
git clone https://github.com/your-username/keyword-analysis-tool.git
cd keyword-analysis-tool
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 3. Configure secrets

```bash
cp .env.example .env
# Edit .env and fill in all four values
```

| Variable | Description |
|---|---|
| `MONGO_URI` | MongoDB Atlas connection string |
| `GOOGLE_CLIENT_ID` | OAuth 2.0 client ID from Google Cloud Console |
| `GOOGLE_CLIENT_SECRET` | OAuth 2.0 client secret |
| `REDIRECT_URI` | `http://localhost:8501` for local dev |
| `COOKIE_SECRET` | Random 32+ char string (run `python -c "import secrets; print(secrets.token_hex(32))"`) |

### 4. Run

```bash
# Load env vars then start Streamlit
export $(grep -v '^#' .env | xargs)
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

---

## Deploying to Streamlit Cloud

1. Push this repository to GitHub (public or private).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → select your repo, branch `main`, file `app.py`.
3. Open **Advanced settings → Secrets** and paste the contents of `.streamlit/secrets.toml.example`, filling in real values.
4. Update `REDIRECT_URI` to `https://<your-app>.streamlit.app` and add that URI to your Google Cloud Console → Credentials → Authorised redirect URIs.
5. Click **Deploy**.

---

## Project structure

```
.
├── app.py                          # Entry point — routing & session management
├── components/
│   ├── login.py                    # Google OAuth flow
│   ├── main_page.py                # PDF upload, NLP pipeline, graph generation
│   └── history_page.py             # Past submissions viewer
├── utils/
│   ├── db.py                       # MongoDB / GridFS helpers
│   ├── graph.py                    # PyVis interactive graph builder
│   ├── metrics.py                  # Standalone metric helpers (library use)
│   └── text_processing.py          # SpaCy tokenisation & PDF text extraction
├── .streamlit/
│   ├── config.toml                 # Upload size limit, usage stats off
│   └── secrets.toml.example        # Template for Streamlit Cloud secrets
├── .env.example                    # Template for local secrets
├── .gitignore                      # Excludes .env, __pycache__, generated files
└── requirements.txt
```

---

## Security notes

- All secrets are environment variables — none are in source code.
- `OAUTHLIB_INSECURE_TRANSPORT` is only enabled when `REDIRECT_URI` starts with `http://` (local dev only).
- File uploads are validated by magic bytes (not just extension) and capped at 20 MB.
- Graph HTML and legend PNG are written to unique temp files per request — no concurrency collision between users.
- `delete_submission` verifies the requesting user owns the submission before deleting.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `KeyError: 'MONGO_URI'` | `.env` not loaded or variable missing — see step 3 |
| `OAuth state mismatch` | Browser blocked cookies, or you navigated back — click Sign in again |
| Blank graph on History page | GridFS file was deleted from Atlas, or ObjectId mismatch |
| `KMeans n_clusters > n_samples` | Fewer keywords than clusters — app auto-adjusts; try a higher top-% slider |
| Slow first load | Expected — SpaCy and Sentence-BERT initialise on first run, then cache |

---

## Acknowledgements

- [Streamlit](https://streamlit.io/) — UI framework
- [SpaCy](https://spacy.io/) — NLP tokenisation
- [Sentence Transformers](https://www.sbert.net/) — semantic embeddings
- [PyVis](https://pyvis.readthedocs.io/) — interactive network visualisation
- [NetworkX](https://networkx.org/) — graph algorithms
- [MongoDB Atlas](https://www.mongodb.com/atlas) — cloud database
