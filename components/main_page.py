import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import math
import io
import tempfile
import os
from collections import defaultdict, Counter

from sentence_transformers import SentenceTransformer, util
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

from utils.text_processing import extract_text_from_pdf, preprocess_text
from utils.db import save_file, save_submission
from utils.graph import create_interactive_graph

# ---------------------------------------------------------------------------
# Model loading — cached globally so it is only loaded once per process.
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading NLP model…")
def load_semantic_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


# Size-safety constants
MAX_FILE_BYTES = 20 * 1024 * 1024   # 20 MB hard limit
MAX_DOC_CHARS  = 1_000_000
SAFE_CHUNK_SIZE = 100_000
OVERLAP = 1_000

# Supported MIME magic bytes for PDF validation
PDF_MAGIC = b"%PDF"


def _validate_pdf(raw: bytes) -> bool:
    """Return True only if the file starts with the PDF magic bytes."""
    return raw[:4] == PDF_MAGIC


def main_page(user_email: str):
    st.title("Advanced Keyword Analysis for a Single Paper")
    st.write(
        "Extract top keywords, compute semantic similarity and intra-document "
        "co-occurrence, and visualise relationships within a single paper."
    )

    semantic_model = load_semantic_model()

    uploaded_file = st.file_uploader(
        "Upload a single PDF paper",
        type=["pdf"],
        accept_multiple_files=False,
    )

    if not uploaded_file:
        st.warning("Please upload a PDF file before generating results.")
        st.stop()

    # ── File validation ────────────────────────────────────────────────────
    name = getattr(uploaded_file, "name", "") or ""
    if not name.lower().endswith(".pdf"):
        st.error("❌ Invalid file type. Please upload a valid PDF file.")
        st.stop()

    raw = uploaded_file.read()

    if len(raw) > MAX_FILE_BYTES:
        st.error(f"❌ File too large ({len(raw) / 1e6:.1f} MB). Maximum allowed size is 20 MB.")
        st.stop()

    if not _validate_pdf(raw):
        st.error("❌ File does not appear to be a valid PDF (magic bytes check failed).")
        st.stop()

    # ── Text extraction ────────────────────────────────────────────────────
    text = extract_text_from_pdf(io.BytesIO(raw))
    doc_name = name

    if not text or not text.strip():
        st.error("❌ Could not extract any text from this PDF. It may be a scanned image.")
        st.stop()

    top_percent = st.slider("Select top percentage of keywords:", 5, 50, 10)

    if not st.button("Click to Generate Results"):
        return

    # ── Tokenisation (with chunking for large docs) ────────────────────────
    if len(text) > SAFE_CHUNK_SIZE:
        st.info(
            f"⏳ Large document ({len(text):,} chars) — processing in overlapping chunks…"
        )
        tokens: list[str] = []
        start = 0
        while start < len(text):
            end = min(start + SAFE_CHUNK_SIZE, len(text))
            tokens.extend(preprocess_text(text[start:end]))
            start = end - OVERLAP if end < len(text) else end
    else:
        tokens = preprocess_text(text)

    if not tokens:
        st.error("❌ No usable tokens extracted. The document may be empty or unsupported.")
        st.stop()

    # ── Quick-guide expander ───────────────────────────────────────────────
    with st.expander("📖 Quick guide — what am I looking at?", expanded=False):
        st.markdown(
            """
            **Tables**
            - *Intra-Doc Co-occurrence Matrix* — how often two keywords appear within 5 words of each other.
            - *Semantic Similarity Scores* — cosine similarity (0–1) from Sentence-BERT.
            - *Centrality Metrics* — which keywords act as hubs or bridges.
            - *Cluster Cohesion* — how tightly each colour group hangs together.
            """
        )

    # ── TF-IDF ─────────────────────────────────────────────────────────────
    processed = " ".join(tokens)
    vec = TfidfVectorizer(stop_words="english", max_features=100, ngram_range=(1, 3))
    tfidf_vals = vec.fit_transform([processed]).toarray().flatten()
    feats = vec.get_feature_names_out()
    tfidf_scores = dict(zip(feats, tfidf_vals))
    sorted_feats = sorted(tfidf_scores.items(), key=lambda x: x[1], reverse=True)
    global_keywords = [w for w, _ in sorted_feats]

    top_n = max(1, int(len(global_keywords) * (top_percent / 100)))
    top_keywords = global_keywords[:top_n]
    st.subheader(f"Top {top_percent}% Keywords ({top_n} total):")
    st.write(top_keywords)

    # ── Intra-document co-occurrence ───────────────────────────────────────
    intra_cooc: dict = defaultdict(int)
    window = 7
    kw_set = set(top_keywords)
    for i in range(len(tokens) - window + 1):
        win = tokens[i : i + window]
        kws = [t for t in win if t in kw_set]
        for a in range(len(kws)):
            for b in range(a + 1, len(kws)):
                intra_cooc[tuple(sorted([kws[a], kws[b]]))] += 1

    intra_df = pd.DataFrame(
        [(a, b, c) for (a, b), c in intra_cooc.items()],
        columns=["Keyword 1", "Keyword 2", "Intra-Doc Count"],
    )
    st.subheader("Intra-Document Co-occurrence Matrix:")
    st.write(intra_df)

    # ── Semantic similarity ────────────────────────────────────────────────
    embs = semantic_model.encode(top_keywords, convert_to_tensor=True)
    sim_mat = util.cos_sim(embs, embs).cpu().numpy()

    top3: dict = {}
    for i, kw in enumerate(top_keywords):
        sims = [(top_keywords[j], sim_mat[i][j]) for j in range(len(top_keywords)) if i != j]
        sims.sort(key=lambda x: x[1], reverse=True)
        top3[kw] = [(k, f"{s:.2f}") for k, s in sims[:3]]

    rows = []
    for kw, lst in top3.items():
        row = {"Keyword": kw}
        for idx, (k, s) in enumerate(lst, 1):
            row[f"Top {idx}"] = k
            row[f"Score {idx}"] = s
        rows.append(row)
    st.subheader("Top 3 Semantically Similar Keywords:")
    st.write(pd.DataFrame(rows))

    sim_rows = [
        {
            "Keyword Pair": f"{top_keywords[i]}, {top_keywords[j]}",
            "Similarity": f"{sim_mat[i][j]:.2f}",
        }
        for i in range(len(top_keywords))
        for j in range(i + 1, len(top_keywords))
    ]
    st.subheader("Semantic Similarity Scores:")
    st.write(pd.DataFrame(sim_rows))

    # ── Clustering — guard against too few keywords ────────────────────────
    n_clusters = min(3, len(top_keywords))
    labels = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto").fit_predict(
        embs.cpu().numpy()
    )
    cluster_df = pd.DataFrame({"Keyword": top_keywords, "Cluster": labels})
    st.subheader("Keyword Clusters:")
    st.write(cluster_df)

    # ── Centrality metrics ─────────────────────────────────────────────────
    G = nx.Graph()
    for kw in top_keywords:
        G.add_node(kw)
    for i in range(len(top_keywords)):
        for j in range(i + 1, len(top_keywords)):
            sim = float(sim_mat[i][j])
            if sim > 0.4:
                G.add_edge(top_keywords[i], top_keywords[j], weight=sim, type="semantic")
    max_co = max(intra_cooc.values(), default=1)
    for (a, b), cnt in intra_cooc.items():
        w = cnt / max_co
        if w > 0.1:
            G.add_edge(a, b, weight=w, type="intra_cooc")

    deg = nx.degree_centrality(G)
    btw = nx.betweenness_centrality(G, weight="weight")
    clo = nx.closeness_centrality(G)

    cent_df = pd.DataFrame({
        "Keyword": top_keywords,
        "Degree Centrality": [deg[k] for k in top_keywords],
        "Betweenness Centrality": [btw[k] for k in top_keywords],
        "Closeness Centrality": [clo[k] for k in top_keywords],
    })
    st.subheader("Keyword Centrality Metrics:")
    st.write(cent_df)

    # ── Cluster cohesion ───────────────────────────────────────────────────
    intra_density: dict = {}
    for c in set(labels):
        nodes = [kw for kw, lab in zip(top_keywords, labels) if lab == c]
        if len(nodes) < 2:
            intra_density[c] = 0.0
        else:
            sub = G.subgraph(nodes)
            e = sub.number_of_edges()
            p = len(nodes) * (len(nodes) - 1) / 2
            intra_density[c] = e / p if p else 0.0

    inter_conn: dict = defaultdict(int)
    for u, v in G.edges():
        cu = labels[top_keywords.index(u)]
        cv = labels[top_keywords.index(v)]
        if cu != cv:
            inter_conn[tuple(sorted([cu, cv]))] += 1

    st.subheader("Cluster Cohesion Metrics:")
    st.markdown("**Intra-Cluster Density:**")
    st.write(pd.DataFrame([{"Cluster": c, "Density": intra_density[c]} for c in intra_density]))
    st.markdown("**Inter-Cluster Connectivity:**")
    st.write(pd.DataFrame([{"Cluster Pair": f"{a}-{b}", "Count": v} for (a, b), v in inter_conn.items()]))

    # ── Keyword entropy ────────────────────────────────────────────────────
    cnts = Counter([t for t in tokens if t in kw_set])
    tot = sum(cnts.values())
    ent = {
        kw: (-(cnts[kw] / tot) * math.log2(cnts[kw] / tot) if tot and cnts[kw] else 0)
        for kw in top_keywords
    }
    st.subheader("Keyword Diversity Metrics (Entropy):")
    st.write(pd.DataFrame([{"Keyword": kw, "Entropy": ent[kw]} for kw in top_keywords]))

    # ── Interactive graph — write to temp files to avoid concurrency clash ─
    with st.expander("💡 What the graph shows:", expanded=False):
        st.markdown(
            """
            - **Grey line** = semantic similarity — keywords share similar meaning in embedding space.
            - **Red line** = in-text co-occurrence — keywords appear within ±5 words of each other.
            - **Node size** ∝ TF-IDF score — larger nodes are more distinctive to this document.
            """
        )

    centrality_metrics = {
        "degree_centrality": deg,
        "betweenness_centrality": btw,
        "closeness_centrality": clo,
    }

    # Use named temp files so concurrent users never overwrite each other
    with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as tf_html, \
         tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf_png:
        tmp_html_path = tf_html.name
        tmp_png_path  = tf_png.name

    try:
        graph_file, legend_path = create_interactive_graph(
            top_keywords,
            sim_mat,
            labels,
            tfidf_scores,
            intra_cooc,
            centrality_metrics,
            top3,
            html_path=tmp_html_path,
            legend_path=tmp_png_path,
        )

        st.subheader("Keyword Association Graph (Semantic + Intra-Doc Co-occurrence):")
        st.write("Gray edges = Semantic similarity · Red edges = Intra-doc co-occurrence · Bubble size ∝ TF-IDF score")
        st.components.v1.html(open(graph_file, "r", encoding="utf-8").read(), height=600)
        st.image(legend_path, caption="Cluster Legend", use_container_width=True)

        # Persist to MongoDB
        with open(graph_file, "rb") as f:
            gf = save_file(f.read(), os.path.basename(graph_file), metadata={"owner": user_email})
        with open(legend_path, "rb") as f:
            lg = save_file(f.read(), os.path.basename(legend_path), metadata={"owner": user_email})
        save_submission(user_email, doc_name, str(gf), str(lg))

    finally:
        # Clean up temp files regardless of success / failure
        for p in (tmp_html_path, tmp_png_path):
            try:
                os.unlink(p)
            except OSError:
                pass
