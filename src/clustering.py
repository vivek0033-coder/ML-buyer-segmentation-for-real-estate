"""K-Means and hierarchical clustering, model selection and evaluation."""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from scipy.cluster.hierarchy import linkage

from src import config


def evaluate_k_range(X: np.ndarray) -> pd.DataFrame:
    """Run K-Means and Ward hierarchical clustering for each candidate k."""
    rows = []
    for k in range(config.K_MIN, config.K_MAX + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=config.RANDOM_STATE).fit(X)
        hc = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X)
        rows.append(
            {
                "k": k,
                "inertia": km.inertia_,
                "silhouette_kmeans": silhouette_score(X, km.labels_),
                "silhouette_hierarchical": silhouette_score(X, hc.labels_),
                "davies_bouldin": davies_bouldin_score(X, km.labels_),
                "calinski_harabasz": calinski_harabasz_score(X, km.labels_),
                "ari_kmeans_vs_hierarchical": adjusted_rand_score(km.labels_, hc.labels_),
            }
        )
    return pd.DataFrame(rows)


def fit_final_models(X: np.ndarray, k: int):
    """Fit the final K-Means and hierarchical models."""
    km = KMeans(n_clusters=k, n_init=50, random_state=config.RANDOM_STATE).fit(X)
    hc = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X)
    return km, hc


def pca_projection(X: np.ndarray, n_components: int = 2):
    """Project the feature matrix to 2D for visualisation."""
    pca = PCA(n_components=n_components, random_state=config.RANDOM_STATE)
    return pca.fit_transform(X), pca


def ward_linkage(X: np.ndarray, sample: int = 300) -> np.ndarray:
    """Linkage matrix on a random sample, used for the dendrogram."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    idx = rng.choice(len(X), size=min(sample, len(X)), replace=False)
    return linkage(X[idx], method="ward")
