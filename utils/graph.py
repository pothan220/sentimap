import networkx as nx
from pyvis.network import Network
import matplotlib.pyplot as plt
import numpy as np


def create_interactive_graph(
    keywords,
    semantic_scores,
    clusters,
    tfidf_scores,
    intra_cooc_dict,
    centrality_metrics,
    top_3_similar,
    html_path: str = "keyword_graph.html",   # caller supplies unique temp path
    legend_path: str = "cluster_legend.png",
):
    """
    Build a NetworkX graph, convert to PyVis, save to caller-supplied paths.
    Accepts explicit output paths so concurrent requests never collide.
    Returns (html_path, legend_path).
    """
    n = len(keywords)

    # Node sizes from TF-IDF (range 10–50)
    tfidf_vals = np.array([tfidf_scores.get(kw, 0) for kw in keywords])
    if tfidf_vals.max() > tfidf_vals.min():
        norm = (tfidf_vals - tfidf_vals.min()) / (tfidf_vals.max() - tfidf_vals.min())
        sizes = 10 + norm * 40
    else:
        sizes = np.full(n, 20.0)

    cluster_colors = {
        0: "#FF6B6B", 1: "#4ECDC4", 2: "#FFD93D",
        3: "#6A0573", 4: "#00A86B",
    }

    cooc_map: dict = {kw: [] for kw in keywords}
    for (a, b), cnt in intra_cooc_dict.items():
        if a != b:
            cooc_map[a].append((b, cnt))
            cooc_map[b].append((a, cnt))

    G = nx.Graph()
    for i, kw in enumerate(keywords):
        size  = float(sizes[i])
        cl    = int(clusters[i])
        color = cluster_colors.get(cl, "#888888")

        deg = centrality_metrics["degree_centrality"].get(kw, 0.0)
        bet = centrality_metrics["betweenness_centrality"].get(kw, 0.0)
        clo = centrality_metrics["closeness_centrality"].get(kw, 0.0)
        cent_txt = (
            f"\nConnections: {deg:.2f}"
            f"\nBridge Score: {bet:.4f}"
            f"\nCloseness: {clo:.2f}"
        )

        top3_txt = "\nTop Semantic Matches: " + ", ".join(
            f"{k} ({s})" for k, s in top_3_similar.get(kw, [])
        )

        coocs = sorted(cooc_map[kw], key=lambda x: x[1], reverse=True)[:5]
        cooc_txt = (
            "\nNearby Words: " + ", ".join(f"{w} ({c})" for w, c in coocs)
            if coocs else "\nNearby Words: None"
        )

        title = (
            f"Keyword: {kw}"
            f"\nTF-IDF: {tfidf_scores.get(kw, 0):.4f}"
            f"\nCluster: {cl}"
            f"{cent_txt}{top3_txt}{cooc_txt}"
        )

        G.add_node(kw, size=size, color=color, title=title, group=cl)

    threshold = 0.4
    for i in range(n):
        for j in range(i + 1, n):
            sim = float(semantic_scores[i][j])
            if sim > threshold:
                G.add_edge(keywords[i], keywords[j], weight=sim,
                           title=f"Similarity: {sim:.2f}", type="semantic")

    max_co = max(intra_cooc_dict.values(), default=1)
    for (a, b), cnt in intra_cooc_dict.items():
        if a == b:
            continue
        w = cnt / max_co
        if w > 0.1:
            G.add_edge(a, b, weight=w,
                       title=f"Intra-Doc Co-occurrence: {cnt}", type="intra_cooc")

    G.remove_edges_from(nx.selfloop_edges(G))

    net = Network(height="600px", width="100%", notebook=False)
    net.from_nx(G)

    for node in net.nodes:
        attrs = G.nodes[node["id"]]
        node["size"]  = attrs.get("size", 20)
        node["color"] = attrs.get("color", "#888888")
        node["title"] = attrs.get("title", "")
        node["group"] = attrs.get("group", 0)

    for edge in net.edges:
        u, v = edge["from"], edge["to"]
        data = G.edges.get((u, v), G.edges.get((v, u), {}))
        wt = data.get("weight", 1.0)
        et = data.get("type", "semantic")
        edge["width"] = float(wt) * 5
        if et == "semantic":
            edge["color"] = "#888888"
            edge["label"] = f"{wt:.2f}"
        else:
            edge["color"] = "#FF9999"
            title = data.get("title", "")
            cnt = title.split(":")[-1].strip() if ":" in title else str(int(round(wt)))
            edge["label"] = cnt

    net.set_options("""
    {
      "physics": {
        "barnesHut": {
          "gravitationalConstant": -8000,
          "springLength": 150,
          "springConstant": 0.05
        }
      },
      "interaction": {
        "zoomView": true,
        "dragView": true,
        "navigationButtons": true,
        "hover": true
      },
      "edges": {
        "font": {"size": 12, "align": "middle"}
      }
    }
    """)

    net.save_graph(html_path)

    # Legend
    fig, ax = plt.subplots(figsize=(4, max(1, len(set(clusters)) * 0.5)))
    for c in sorted(set(clusters)):
        ax.scatter([], [], c=cluster_colors.get(c, "#888888"), label=f"Cluster {c}")
    ax.legend(title="Clusters", frameon=False, loc="center")
    ax.axis("off")
    plt.savefig(legend_path, bbox_inches="tight")
    plt.close(fig)

    return html_path, legend_path
