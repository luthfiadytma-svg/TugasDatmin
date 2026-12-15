"""Eksperimen interaktif. Fungsi fit, sampling, evaluasi & profil dari app.py tim.
Hasil utama dibaca dari CSV. ID eksplorasi tidak diberi nama segmen utama.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
import streamlit as st
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


def get_feature_matrix(
    frame: pd.DataFrame, features: Iterable[str]
) -> tuple[np.ndarray, StandardScaler]:
    features = list(features)
    values = frame[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    values = values.fillna(values.median()).clip(lower=0)
    transformed = np.log1p(values)
    scaler = StandardScaler()
    return scaler.fit_transform(transformed), scaler


@st.cache_data(show_spinner=False, max_entries=12)
def fit_kmeans_cached(
    frame: pd.DataFrame, features: tuple[str, ...], k: int
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    work = frame.dropna(subset=["Customer ID"]).copy().reset_index(drop=True)
    X, _ = get_feature_matrix(work, features)
    model = KMeans(n_clusters=int(k), random_state=42, n_init=20)
    labels = model.fit_predict(X)
    work["Cluster_Model"] = labels.astype(int)
    metrics = cluster_metrics(X, labels, sample_cap=3000)
    metrics.update(
        {
            "Inertia": float(model.inertia_),
            "Jumlah Cluster Aktual": int(pd.Series(labels).nunique()),
            "Jumlah Pelanggan": len(work),
        }
    )
    pca_xy = PCA(n_components=2, random_state=42).fit_transform(X)
    work["PC1"] = pca_xy[:, 0]
    work["PC2"] = pca_xy[:, 1]
    profile = cluster_profile_from_labels(work, "Cluster_Model")
    return work, metrics, profile


@st.cache_data(show_spinner=False, max_entries=8)
def evaluate_kmeans_cached(
    frame: pd.DataFrame, features: tuple[str, ...], max_k: int = 8
) -> pd.DataFrame:
    work = frame.dropna(subset=["Customer ID"]).copy().reset_index(drop=True)
    X, _ = get_feature_matrix(work, features)
    rows = []
    for k in range(2, min(max_k, len(work) - 1) + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = model.fit_predict(X)
        metrics = cluster_metrics(X, labels, sample_cap=2500)
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": metrics["Silhouette Score"],
                "davies_bouldin": metrics["Davies-Bouldin Index"],
                "calinski_harabasz": metrics["Calinski-Harabasz Index"],
            }
        )
    return pd.DataFrame(rows)


def safe_silhouette(X: np.ndarray, labels: np.ndarray, sample_cap: int = 2500) -> float:
    """Compute silhouette on a deterministic stratified sample so small clusters remain represented."""
    labels = np.asarray(labels)
    unique = np.unique(labels)
    n = len(labels)
    if len(unique) < 2 or len(unique) >= n:
        return float("nan")
    if n <= sample_cap:
        return float(silhouette_score(X, labels))

    rng = np.random.default_rng(42)
    label_indices = {label: np.flatnonzero(labels == label) for label in unique}
    chosen = []
    remaining = sample_cap
    for label in unique:
        indices = label_indices[label]
        quota = max(1, round(sample_cap * len(indices) / n))
        quota = min(quota, len(indices), remaining)
        chosen.extend(rng.choice(indices, size=quota, replace=False).tolist())
        remaining -= quota
    if remaining > 0:
        available = np.setdiff1d(np.arange(n), np.asarray(chosen, dtype=int), assume_unique=False)
        if len(available):
            extra = rng.choice(available, size=min(remaining, len(available)), replace=False)
            chosen.extend(extra.tolist())
    chosen = np.asarray(chosen, dtype=int)
    sampled_labels = labels[chosen]
    if len(np.unique(sampled_labels)) < 2 or len(np.unique(sampled_labels)) >= len(sampled_labels):
        return float("nan")
    return float(silhouette_score(X[chosen], sampled_labels))


def cluster_metrics(X: np.ndarray, labels: np.ndarray, sample_cap: int = 2500) -> dict:
    labels = np.asarray(labels)
    unique = np.unique(labels)
    valid = 2 <= len(unique) < len(labels)
    if not valid:
        return {
            "Silhouette Score": float("nan"),
            "Davies-Bouldin Index": float("nan"),
            "Calinski-Harabasz Index": float("nan"),
        }
    return {
        "Silhouette Score": safe_silhouette(X, labels, sample_cap),
        "Davies-Bouldin Index": float(davies_bouldin_score(X, labels)),
        "Calinski-Harabasz Index": float(calinski_harabasz_score(X, labels)),
    }


def cluster_profile_from_labels(frame: pd.DataFrame, label_col: str) -> pd.DataFrame:
    profile = (
        frame.groupby(label_col)
        .agg(
            Customer_Count=("Customer ID", "count"),
            Recency_Median=("Recency", "median"),
            Frequency_Median=("Frequency", "median"),
            Monetary_Median=("Monetary", "median"),
            Recency_Mean=("Recency", "mean"),
            Frequency_Mean=("Frequency", "mean"),
            Monetary_Mean=("Monetary", "mean"),
        )
        .reset_index()
        .rename(columns={label_col: "Cluster"})
    )
    total = profile["Customer_Count"].sum()
    profile["Customer_Share_Percent"] = profile["Customer_Count"] / total * 100 if total else 0
    return profile


HIERARCHICAL_SAMPLE_CAP = 3000


def deterministic_sample(
    frame: pd.DataFrame, sample_cap: int = HIERARCHICAL_SAMPLE_CAP
) -> pd.DataFrame:
    work = frame.dropna(subset=["Customer ID"]).copy()
    if len(work) > sample_cap:
        work = work.sample(n=sample_cap, random_state=42)
    return work.reset_index(drop=True)


@st.cache_data(show_spinner=False, max_entries=12)
def fit_hierarchical_cached(
    frame: pd.DataFrame,
    features: tuple[str, ...],
    k: int,
    linkage_method: str,
    metric: str,
) -> tuple[pd.DataFrame, dict, pd.DataFrame, dict]:
    work = deterministic_sample(frame)
    X, _ = get_feature_matrix(work, features)
    z = linkage(X, method=linkage_method, metric=metric, optimal_ordering=False)
    labels = fcluster(z, t=int(k), criterion="maxclust")
    work["Cluster_Hierarchical"] = labels.astype(int)
    metrics = cluster_metrics(X, labels, sample_cap=2000)
    metrics.update(
        {
            "Jumlah Cluster Aktual": int(pd.Series(labels).nunique()),
            "Jumlah Pelanggan dalam Sampel": len(work),
            "Cakupan Sampel (%)": float(len(work) / len(frame) * 100) if len(frame) else 0.0,
        }
    )
    pca_xy = PCA(n_components=2, random_state=42).fit_transform(X)
    work["PC1"] = pca_xy[:, 0]
    work["PC2"] = pca_xy[:, 1]
    profile = cluster_profile_from_labels(work, "Cluster_Hierarchical")
    dendro = dendrogram(z, truncate_mode="lastp", p=32, show_leaf_counts=True, no_plot=True)
    return work, metrics, profile, dendro


@st.cache_data(show_spinner=False, max_entries=8)
def compare_models_cached(
    frame: pd.DataFrame,
    features: tuple[str, ...],
    k: int,
    linkage_method: str,
    metric: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit both algorithms on the same deterministic customer sample."""
    work = deterministic_sample(frame)
    X, _ = get_feature_matrix(work, features)

    km = KMeans(n_clusters=int(k), random_state=42, n_init=20)
    km_labels = km.fit_predict(X)
    z = linkage(X, method=linkage_method, metric=metric, optimal_ordering=False)
    hc_labels = fcluster(z, t=int(k), criterion="maxclust")

    rows = []
    for name, labels in [("K-Means", km_labels), ("Hierarchical", hc_labels)]:
        rows.append(
            {
                "Model": name,
                **cluster_metrics(X, labels, sample_cap=2000),
                "Jumlah Cluster Aktual": int(pd.Series(labels).nunique()),
            }
        )
    work["KMeans_Cluster"] = km_labels.astype(int)
    work["Hierarchical_Cluster"] = hc_labels.astype(int)
    metrics = pd.DataFrame(rows)
    km_profile = cluster_profile_from_labels(work, "KMeans_Cluster").assign(Model="K-Means")
    hc_profile = cluster_profile_from_labels(work, "Hierarchical_Cluster").assign(Model="Hierarchical")
    profiles = pd.concat([km_profile, hc_profile], ignore_index=True)
    return work, metrics, profiles
