import numpy as np
import networkx as nx
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

def compute_semantic_similarity(keywords):
    kws = [kw for kw,_ in keywords]
    emb = model.encode(kws)
    sims={}
    for i in range(len(kws)):
        for j in range(i+1,len(kws)):
            sims[(kws[i],kws[j])] = float(cosine_similarity([emb[i]],[emb[j]])[0][0])
    return sims

def cluster_keywords(keywords, n_clusters=3):
    kws=[kw for kw,_ in keywords]
    emb=model.encode(kws)
    labels=KMeans(n_clusters=n_clusters, random_state=42).fit_predict(emb)
    clusters={}
    for kw,lab in zip(kws,labels):
        clusters.setdefault(int(lab),[]).append(kw)
    return clusters

def compute_centrality_metrics(G:nx.Graph):
    return {
        "degree": nx.degree_centrality(G),
        "betweenness": nx.betweenness_centrality(G, weight="weight"),
        "closeness": nx.closeness_centrality(G),
    }

def compute_cluster_metrics(clusters:dict):
    return {cid: len(kws) for cid,kws in clusters.items()}

def compute_diversity_metrics(similarities:dict):
    vals=list(similarities.values())
    return {
        "average_similarity": float(np.mean(vals)) if vals else 0.0,
        "std_similarity": float(np.std(vals)) if vals else 0.0,
    }
