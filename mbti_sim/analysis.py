"""Single-cell-style analysis of a response matrix.

people  ~ cells,  items ~ genes,  Likert scores ~ expression,  MBTI type ~ cell type.

Pipeline: z-score items -> PCA -> (kNN graph -> Louvain) + UMAP / t-SNE for
display, plus several clusterings of the PCA space, each compared with the
known true type.
"""
from __future__ import annotations

import warnings

import networkx as nx
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import kneighbors_graph


def standardise(X: np.ndarray) -> np.ndarray:
    Z = X.astype(float)
    Z -= Z.mean(0)
    sd = Z.std(0)
    return Z / np.where(sd > 0, sd, 1.0)


def varimax(L: np.ndarray, gamma: float = 1.0, iters: int = 100, tol: float = 1e-8) -> np.ndarray:
    """Varimax rotation of a loading matrix (items x factors)."""
    p, k = L.shape
    R = np.eye(k)
    d = 0.0
    for _ in range(iters):
        Lr = L @ R
        u, s, vt = np.linalg.svd(L.T @ (Lr ** 3 - (gamma / p) * Lr @ np.diag((Lr ** 2).sum(0))))
        R = u @ vt
        d_new = s.sum()
        if d_new < d * (1 + tol):
            break
        d = d_new
    return L @ R


def pca(Z: np.ndarray, n_components: int = 10, seed: int = 0):
    model = PCA(n_components=min(Z.shape[1], max(n_components, 15)), random_state=seed).fit(Z)
    scores = model.transform(Z)
    loadings = model.components_.T * np.sqrt(model.explained_variance_)  # items x comps
    return scores, model.explained_variance_ratio_, loadings


def umap_embed(Y: np.ndarray, seed: int = 0) -> np.ndarray:
    import umap  # imported lazily: numba compile is slow
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=seed).fit_transform(Y)


def tsne_embed(Y: np.ndarray, seed: int = 0) -> np.ndarray:
    return TSNE(n_components=2, perplexity=30, init="pca", random_state=seed).fit_transform(Y)


def louvain(Y: np.ndarray, k: int = 15, resolution: float = 1.0, seed: int = 0) -> np.ndarray:
    """Graph clustering on a symmetric kNN graph, as Seurat / Scanpy do."""
    A = kneighbors_graph(Y, n_neighbors=k, include_self=False)
    A = A.maximum(A.T)
    G = nx.from_scipy_sparse_array(A)
    comms = nx.community.louvain_communities(G, resolution=resolution, seed=seed)
    labels = np.empty(Y.shape[0], dtype=int)
    for c, members in enumerate(sorted(comms, key=len, reverse=True)):
        labels[list(members)] = c
    return labels


def cluster_all(pc4: np.ndarray, pc10: np.ndarray, emb_umap: np.ndarray | None,
                k: int = 16, seed: int = 0) -> dict[str, np.ndarray]:
    out = {
        "kmeans_pca": KMeans(k, n_init=10, random_state=seed).fit_predict(pc4),
        "gmm_pca": GaussianMixture(k, covariance_type="full", n_init=3,
                                   random_state=seed).fit(pc4).predict(pc4),
        "ward_pca": AgglomerativeClustering(k, linkage="ward").fit_predict(pc4),
        "louvain_knn": louvain(pc10, seed=seed),
    }
    if emb_umap is not None:
        out["kmeans_umap"] = KMeans(k, n_init=10, random_state=seed).fit_predict(emb_umap)
    return out


def bic_curve(pc4: np.ndarray, kmax: int = 24, n_init: int = 2, seed: int = 0) -> list[float]:
    """BIC of a full-covariance Gaussian mixture for k = 1..kmax (lower is better)."""
    return [float(GaussianMixture(k, covariance_type="full", n_init=n_init,
                                  random_state=seed).fit(pc4).bic(pc4))
            for k in range(1, kmax + 1)]


def agreement(truth: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    return {"ari": float(adjusted_rand_score(truth, labels)),
            "nmi": float(normalized_mutual_info_score(truth, labels)),
            "n_clusters": int(len(np.unique(labels)))}


def silhouette(Y: np.ndarray, truth: np.ndarray, seed: int = 0) -> float:
    n = min(len(truth), 3000)
    return float(silhouette_score(Y, truth, sample_size=n, random_state=seed))
