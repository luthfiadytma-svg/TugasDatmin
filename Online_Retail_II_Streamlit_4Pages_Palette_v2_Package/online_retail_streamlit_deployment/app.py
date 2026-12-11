from __future__ import annotations

from pathlib import Path
from typing import Iterable
import ast
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================================
# 1. APP CONFIGURATION & DESIGN SYSTEM
# ============================================================================

BASE_DIR = Path(__file__).resolve().parent

NAVY = "#172B4D"  # Midnight Navy
BLUE = "#24476B"  # Deep Blue
GOLD = "#F28C28"  # Vibrant Orange
SAND = "#EAF1F8"  # Light Blue
IVORY = "#F7F9FC"  # Off White
SLATE = "#64748B"  # Slate Gray
WHITE = "#FFFFFF"
STEEL = "#527A9B"  # Steel Blue
ORANGE_SOFT = "#F7B267"  # Soft Orange
BORDER = "#E2E8F0"  # Soft Border
PALETTE = [BLUE, "#527A9B", GOLD, "#F7B267", NAVY, SLATE, SAND, "#8FA9BF"]

st.set_page_config(
    page_title="Online Retail II | Analytics Dashboard",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
      :root {{
        --navy: {NAVY}; --blue: {BLUE}; --gold: {GOLD};
        --sand: {SAND}; --ivory: {IVORY}; --slate: {SLATE};
      }}
      .stApp {{ background: {IVORY}; color: {NAVY}; }}
      [data-testid="stHeader"] {{ background: rgba(248,245,239,.92); }}
      [data-testid="stSidebar"] {{ background: {NAVY}; }}
      [data-testid="stSidebar"] * {{ color: #F8F5EF !important; }}
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{ color: #D8C8A8 !important; }}
      [data-testid="stSidebar"] hr {{ border-color: rgba(216,200,168,.28); }}
      [data-testid="stMetric"] {{
        background: {WHITE}; border: 1px solid rgba(23,42,70,.09);
        border-radius: 14px; padding: 15px 17px; box-shadow: 0 3px 14px rgba(23,42,70,.045);
      }}
      [data-testid="stMetricLabel"] {{ color: {SLATE} !important; font-size: .83rem; }}
      [data-testid="stMetricValue"] {{ color: {NAVY} !important; font-weight: 700; }}
      h1, h2, h3 {{ color: {NAVY}; letter-spacing: -.025em; }}
      h1 {{ font-weight: 760; }}
      h2 {{ font-weight: 700; margin-top: .35rem; }}
      h3 {{ font-weight: 650; }}
      .hero {{
        background: linear-gradient(115deg, {NAVY} 0%, {BLUE} 62%, #527A9B 100%);
        padding: 25px 28px; border-radius: 18px; color: {WHITE};
        margin: 4px 0 22px 0; box-shadow: 0 8px 24px rgba(23,42,70,.12);
      }}
      .hero h1 {{ color: {WHITE}; margin: 0 0 6px 0; font-size: 1.9rem; }}
      .hero p {{ color: #EAF6FF; margin: 0; font-size: .94rem; }}
      .eyebrow {{ text-transform: uppercase; letter-spacing: .13em; font-size: .69rem; font-weight: 750; color: {GOLD}; margin-bottom: 7px; }}
      .section-note {{ color: {SLATE}; font-size: .87rem; margin-top: -8px; margin-bottom: 12px; }}
      .insight-card {{
        background: {WHITE}; border-left: 4px solid {GOLD}; border-radius: 10px;
        padding: 13px 16px; margin: 7px 0; box-shadow: 0 2px 10px rgba(23,42,70,.035);
      }}
      .insight-card b {{ color: {NAVY}; }}
      .insight-card span {{ color: {SLATE}; font-size: .88rem; }}
      .small-muted {{ color: {SLATE}; font-size: .78rem; }}
      .stButton > button, .stDownloadButton > button {{
        border-radius: 9px; border: 1px solid {BLUE}; color: {BLUE};
        background: {WHITE}; font-weight: 650;
      }}
      .stButton > button:hover, .stDownloadButton > button:hover {{
        border-color: {GOLD}; color: {NAVY}; background: #EEF8FF;
      }}
      div[data-testid="stDataFrame"] {{ border: 1px solid rgba(23,42,70,.09); border-radius: 10px; overflow: hidden; }}
      .block-container {{ padding-top: 1.6rem; padding-bottom: 2.4rem; max-width: 1600px; }}
      [data-testid="stTabs"] button[aria-selected="true"] {{ color: {NAVY}; border-bottom-color: {GOLD}; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================================
# 2. DATA LOADING & VALIDATION
# ============================================================================

@st.cache_data(show_spinner=False)
def load_csv(filename: str) -> pd.DataFrame | None:
    """Load a co-located CSV. Missing optional files return None."""
    path = BASE_DIR / filename
    if not path.exists():
        return None
    try:
        frame = pd.read_csv(path, low_memory=False)
        if frame.empty:
            return frame
        for column in ("InvoiceDate", "Date"):
            if column in frame.columns:
                frame[column] = pd.to_datetime(frame[column], errors="coerce")
        return frame
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    except Exception as exc:
        st.error(f"Gagal membaca `{filename}`: {exc}")
        return None


DATA_FILES = {
    "monthly": "monthly_summary.csv",
    "products": "product_summary.csv",
    "country": "country_summary.csv",
    "rules": "association_rules.csv",
    "rfm": "rfm_customer_segments.csv",
    "profiles": "cluster_profile.csv",
    "apriori_eval": "apriori_model_evaluation.csv",
    "kmeans_eval": "kmeans_model_evaluation.csv",
    "k_selection": "kmeans_model_selection.csv",
    "stockcode_summary": "stockcode_summary.csv",
    "stockcode_audit": "stockcode_audit.csv",
    "invoice": "invoice_summary.csv.gz",
    "product_daily": "product_sales_daily.csv.gz",
}

DATA = {key: load_csv(filename) for key, filename in DATA_FILES.items()}
monthly = DATA["monthly"]
products = DATA["products"]
country = DATA["country"]
rfm = DATA["rfm"]

required = {
    "monthly_summary.csv": monthly,
    "product_summary.csv": products,
    "country_summary.csv": country,
    "rfm_customer_segments.csv": rfm,
    "invoice_summary.csv.gz": DATA["invoice"],
    "product_sales_daily.csv.gz": DATA["product_daily"],
}
missing_required = [name for name, frame in required.items() if frame is None]
empty_required = [name for name, frame in required.items() if frame is not None and frame.empty]

if missing_required or empty_required:
    st.markdown(
        f"""
        <div class="hero">
          <div class="eyebrow">Online Retail II</div>
          <h1>Dashboard belum dapat dimuat</h1>
          <p>File hasil analisis wajib belum tersedia atau tidak berisi data.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if missing_required:
        st.error("File wajib tidak ditemukan: " + ", ".join(missing_required))
    if empty_required:
        st.error("File wajib kosong: " + ", ".join(empty_required))
    st.info(
        "Jalankan notebook `Online_Retail_II_Final_Revisi_Diperbaiki.ipynb` "
        "hingga bagian ekspor deployment. Pastikan seluruh file CSV/CSV.GZ "
        "hasil analisis berada satu folder dengan `app.py`."
    )
    st.stop()

# Defensive type preparation.
for col in ["Invoice_Count", "Units_Sold", "Revenue"]:
    if col in monthly.columns:
        monthly[col] = pd.to_numeric(monthly[col], errors="coerce")
for col in ["Quantity_Sold", "Revenue"]:
    if col in products.columns:
        products[col] = pd.to_numeric(products[col], errors="coerce")
for col in ["Recency", "Frequency", "Monetary", "Cluster", "Customer ID"]:
    if col in rfm.columns:
        rfm[col] = pd.to_numeric(rfm[col], errors="coerce")
if DATA["invoice"] is not None:
    for col in ["Revenue", "Quantity", "Product_Count", "Hour", "Customer_ID"]:
        if col in DATA["invoice"].columns:
            DATA["invoice"][col] = pd.to_numeric(DATA["invoice"][col], errors="coerce")
if DATA["product_daily"] is not None:
    for col in ["Revenue", "Quantity_Sold", "Invoice_Count"]:
        if col in DATA["product_daily"].columns:
            DATA["product_daily"][col] = pd.to_numeric(DATA["product_daily"][col], errors="coerce")

# ============================================================================
# 3. SHARED HELPERS
# ============================================================================


def money(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "£0.00"
    return f"£{float(value):,.2f}"


def integer(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "0"
    return f"{int(round(float(value))):,}"


def percent(value: float | int | None, digits: int = 1) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):.{digits}f}%"


def page_header(title: str, subtitle: str, section: str = "DATA MINING & VISUALIZATION") -> None:
    st.markdown(
        f"""
        <div class="hero">
          <div class="eyebrow">{section}</div>
          <h1>{title}</h1>
          <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(title: str, note: str | None = None) -> None:
    st.subheader(title)
    if note:
        st.markdown(f'<div class="section-note">{note}</div>', unsafe_allow_html=True)


def insight(text: str, label: str = "INSIGHT") -> None:
    st.markdown(
        f'<div class="insight-card"><div class="eyebrow">{label}</div><span>{text}</span></div>',
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, height: int | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        font=dict(family="Arial, sans-serif", color=NAVY, size=12),
        title_font=dict(color=NAVY, size=16),
        legend_title_font=dict(color=NAVY),
        margin=dict(l=20, r=20, t=55, b=25),
        hoverlabel=dict(bgcolor=NAVY, font_color=WHITE),
    )
    if height:
        fig.update_layout(height=height)
    return fig


def show_chart(fig: go.Figure, key: str | None = None, selectable: bool = False):
    """Render Plotly chart; optionally return point-selection state (Streamlit >=1.40)."""
    kwargs = {
        "use_container_width": True,
        "key": key,
        "config": {"displaylogo": False, "responsive": True},
    }
    if selectable:
        kwargs.update({"on_select": "rerun", "selection_mode": "points"})
    return st.plotly_chart(style_fig(fig), **kwargs)


def _selection_points(chart_state) -> list[dict]:
    """Normalize Streamlit Plotly selection state across dict/object interfaces."""
    if chart_state is None:
        return []
    selection = chart_state.get("selection") if isinstance(chart_state, dict) else getattr(chart_state, "selection", None)
    if selection is None:
        return []
    points = selection.get("points", []) if isinstance(selection, dict) else getattr(selection, "points", [])
    return [point for point in points if isinstance(point, dict)]


def show_selection_details(chart_state, title: str, custom_fields: list[str] | None = None) -> None:
    """Show details for points selected by the user in a selectable Plotly chart."""
    points = _selection_points(chart_state)
    if not points:
        return
    rows = []
    fields = custom_fields or []
    for point in points[:50]:
        row = {}
        custom = point.get("customdata")
        if isinstance(custom, (list, tuple, np.ndarray)):
            for idx, field in enumerate(fields):
                if idx < len(custom):
                    value = custom[idx]
                    row[field] = value.item() if isinstance(value, np.generic) else value
        for field in ("x", "y"):
            if field in point and field not in row:
                row[field] = point[field]
        if row:
            rows.append(row)
    if rows:
        st.markdown(f"**Detail pilihan grafik: {title}**")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def download_csv(frame: pd.DataFrame, filename: str, label: str = "Unduh CSV") -> None:
    if frame is None or frame.empty:
        st.caption("Tidak ada baris data untuk diunduh.")
        return
    st.download_button(
        label,
        data=frame.to_csv(index=False).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
    )


def modal_or_unknown(values: pd.Series) -> str:
    values = values.dropna().astype(str)
    if values.empty:
        return "Tidak diketahui"
    modes = values.mode()
    return str(modes.iloc[0] if not modes.empty else values.iloc[0])


def filter_by_global(
    frame: pd.DataFrame | None,
    date_range: tuple,
    selected_countries: list[str],
    date_column: str = "InvoiceDate",
) -> pd.DataFrame | None:
    if frame is None:
        return None
    result = frame.copy()
    if date_column in result.columns and len(date_range) == 2:
        dates = pd.to_datetime(result[date_column], errors="coerce")
        start = pd.Timestamp(date_range[0])
        end = pd.Timestamp(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        result = result.loc[dates.between(start, end)].copy()
    if selected_countries and "Country" in result.columns:
        result = result[result["Country"].isin(selected_countries)].copy()
    return result


def invoice_metric_summary(frame: pd.DataFrame) -> dict:
    if frame is None or frame.empty:
        return {"revenue": 0.0, "transactions": 0, "quantity": 0.0, "customers": 0, "aov": 0.0}
    revenue = float(frame["Revenue"].fillna(0).sum()) if "Revenue" in frame else 0.0
    transactions = int(frame["Invoice"].nunique()) if "Invoice" in frame else int(len(frame))
    quantity = float(frame["Quantity"].fillna(0).sum()) if "Quantity" in frame else 0.0
    customers = int(frame["Customer_ID"].dropna().nunique()) if "Customer_ID" in frame else 0
    return {
        "revenue": revenue,
        "transactions": transactions,
        "quantity": quantity,
        "customers": customers,
        "aov": revenue / transactions if transactions else 0.0,
    }


def group_invoice_metric(frame: pd.DataFrame, granularity: str, metric: str) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["Period", "Value"])
    data = frame.copy()
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    if granularity == "Daily":
        data["Period"] = data["InvoiceDate"].dt.strftime("%Y-%m-%d")
    elif granularity == "Quarterly":
        data["Period"] = data["InvoiceDate"].dt.to_period("Q").astype(str)
    else:
        data["Period"] = data["InvoiceDate"].dt.strftime("%Y-%m")
    metric_column = {"Revenue": "Revenue", "Quantity": "Quantity", "Transactions": "Invoice"}[metric]
    if metric == "Transactions":
        grouped = data.groupby("Period")[metric_column].nunique().rename("Value")
    else:
        grouped = data.groupby("Period")[metric_column].sum(min_count=1).rename("Value")
    return grouped.reset_index().sort_values("Period")


def previous_period_comparison(frame: pd.DataFrame, start, end, countries: list[str]) -> tuple[float, float, float | None]:
    if frame is None or frame.empty:
        return 0.0, 0.0, None
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    duration = max(1, (end_ts - start_ts).days + 1)
    prior_start = start_ts - pd.Timedelta(days=duration)
    prior_end = start_ts - pd.Timedelta(days=1)
    current = filter_by_global(frame, (start, end), countries)
    prior = frame.copy()
    prior["InvoiceDate"] = pd.to_datetime(prior["InvoiceDate"], errors="coerce")
    prior = prior[prior["InvoiceDate"].between(prior_start, prior_end)]
    if countries and "Country" in prior.columns:
        prior = prior[prior["Country"].isin(countries)]
    current_revenue = float(current["Revenue"].sum()) if current is not None and not current.empty else 0.0
    prior_revenue = float(prior["Revenue"].sum()) if not prior.empty else 0.0
    delta = ((current_revenue - prior_revenue) / abs(prior_revenue) * 100) if prior_revenue else None
    return current_revenue, prior_revenue, delta


def normalize_date_range(value, fallback: tuple) -> tuple:
    """Normalize Streamlit date_input output to a valid (start, end) tuple."""
    if isinstance(value, (tuple, list)):
        if len(value) >= 2 and value[0] is not None and value[1] is not None:
            start, end = value[0], value[1]
        elif len(value) == 1 and value[0] is not None:
            start = end = value[0]
        else:
            start, end = fallback
    elif value is not None:
        start = end = value
    else:
        start, end = fallback
    return (min(start, end), max(start, end))


def default_comparison_ranges(data_min, data_max, days: int = 90) -> tuple[tuple, tuple]:
    """Choose two adjacent, non-overlapping default periods inside the data coverage."""
    min_ts, max_ts = pd.Timestamp(data_min).date(), pd.Timestamp(data_max).date()
    span = max(1, min(days, (max_ts - min_ts).days + 1))
    a_end = max_ts
    a_start = max(min_ts, a_end - pd.Timedelta(days=span - 1))
    b_end = a_start - pd.Timedelta(days=1)
    if b_end < min_ts:
        b_start, b_end = min_ts, min(max_ts, min_ts + pd.Timedelta(days=span - 1))
    else:
        b_start = max(min_ts, b_end - pd.Timedelta(days=span - 1))
    return (a_start, a_end), (b_start, b_end)


def compare_period_summaries(
    frame: pd.DataFrame,
    period_a: tuple,
    period_b: tuple,
    countries: list[str],
) -> tuple[dict, dict]:
    """Compare independently selected periods using invoice-level product sales."""
    data_a = filter_by_global(frame, period_a, countries)
    data_b = filter_by_global(frame, period_b, countries)
    return invoice_metric_summary(data_a), invoice_metric_summary(data_b)


def product_data_filtered(date_range: tuple, selected_countries: list[str]) -> pd.DataFrame | None:
    detail = DATA["product_daily"]
    if detail is None:
        return None
    return filter_by_global(detail, date_range, selected_countries, date_column="Date")


def best_k_from_saved() -> int:
    selection = DATA["k_selection"]
    if selection is not None and not selection.empty and {"k", "silhouette"}.issubset(selection.columns):
        valid = selection.dropna(subset=["k", "silhouette"])
        if not valid.empty:
            return int(valid.loc[valid["silhouette"].idxmax(), "k"])
    if "Cluster" in rfm.columns and rfm["Cluster"].notna().any():
        return max(2, int(rfm["Cluster"].nunique()))
    return 2


def get_feature_matrix(frame: pd.DataFrame, features: Iterable[str]) -> tuple[np.ndarray, StandardScaler]:
    features = list(features)
    values = frame[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    values = values.fillna(values.median()).clip(lower=0)
    transformed = np.log1p(values)
    scaler = StandardScaler()
    return scaler.fit_transform(transformed), scaler


@st.cache_data(show_spinner=False, max_entries=12)
def fit_kmeans_cached(frame: pd.DataFrame, features: tuple[str, ...], k: int) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    work = frame.dropna(subset=["Customer ID"]).copy().reset_index(drop=True)
    X, _ = get_feature_matrix(work, features)
    model = KMeans(n_clusters=int(k), random_state=42, n_init=20)
    labels = model.fit_predict(X)
    work["Cluster_Model"] = labels.astype(int)
    metrics = cluster_metrics(X, labels, sample_cap=3000)
    metrics.update({
        "Inertia": float(model.inertia_),
        "Jumlah Cluster Aktual": int(pd.Series(labels).nunique()),
        "Jumlah Pelanggan": int(len(work)),
    })
    pca_xy = PCA(n_components=2, random_state=42).fit_transform(X)
    work["PC1"] = pca_xy[:, 0]
    work["PC2"] = pca_xy[:, 1]
    profile = cluster_profile_from_labels(work, "Cluster_Model")
    return work, metrics, profile


@st.cache_data(show_spinner=False, max_entries=8)
def evaluate_kmeans_cached(frame: pd.DataFrame, features: tuple[str, ...], max_k: int = 8) -> pd.DataFrame:
    work = frame.dropna(subset=["Customer ID"]).copy().reset_index(drop=True)
    X, _ = get_feature_matrix(work, features)
    rows = []
    for k in range(2, min(max_k, len(work) - 1) + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = model.fit_predict(X)
        metrics = cluster_metrics(X, labels, sample_cap=2500)
        rows.append({
            "k": k,
            "inertia": float(model.inertia_),
            "silhouette": metrics["Silhouette Score"],
            "davies_bouldin": metrics["Davies-Bouldin Index"],
            "calinski_harabasz": metrics["Calinski-Harabasz Index"],
        })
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
        quota = max(1, int(round(sample_cap * len(indices) / n)))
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
    profile = frame.groupby(label_col).agg(
        Customer_Count=("Customer ID", "count"),
        Recency_Median=("Recency", "median"),
        Frequency_Median=("Frequency", "median"),
        Monetary_Median=("Monetary", "median"),
        Recency_Mean=("Recency", "mean"),
        Frequency_Mean=("Frequency", "mean"),
        Monetary_Mean=("Monetary", "mean"),
    ).reset_index().rename(columns={label_col: "Cluster"})
    total = profile["Customer_Count"].sum()
    profile["Customer_Share_Percent"] = profile["Customer_Count"] / total * 100 if total else 0
    return profile


HIERARCHICAL_SAMPLE_CAP = 3000


def deterministic_sample(frame: pd.DataFrame, sample_cap: int = HIERARCHICAL_SAMPLE_CAP) -> pd.DataFrame:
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
    metrics.update({
        "Jumlah Cluster Aktual": int(pd.Series(labels).nunique()),
        "Jumlah Pelanggan dalam Sampel": int(len(work)),
        "Cakupan Sampel (%)": float(len(work) / len(frame) * 100) if len(frame) else 0.0,
    })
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
        rows.append({
            "Model": name,
            **cluster_metrics(X, labels, sample_cap=2000),
            "Jumlah Cluster Aktual": int(pd.Series(labels).nunique()),
        })
    work["KMeans_Cluster"] = km_labels.astype(int)
    work["Hierarchical_Cluster"] = hc_labels.astype(int)
    metrics = pd.DataFrame(rows)
    km_profile = cluster_profile_from_labels(work, "KMeans_Cluster").assign(Model="K-Means")
    hc_profile = cluster_profile_from_labels(work, "Hierarchical_Cluster").assign(Model="Hierarchical")
    profiles = pd.concat([km_profile, hc_profile], ignore_index=True)
    return work, metrics, profiles


def format_rule_item(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.startswith("frozenset("):
        try:
            parsed = ast.literal_eval(text.replace("frozenset", "set", 1))
            if isinstance(parsed, set):
                return ", ".join(sorted(map(str, parsed)))
        except Exception:
            pass
    return text.replace("{", "").replace("}", "").replace("(", "").replace(")", "")


# ============================================================================
# 4. GLOBAL SIDEBAR FILTERS & NAVIGATION
# ============================================================================

invoice_all = DATA["invoice"]
if invoice_all is not None and "InvoiceDate" in invoice_all.columns:
    data_min = pd.to_datetime(invoice_all["InvoiceDate"], errors="coerce").min().date()
    data_max = pd.to_datetime(invoice_all["InvoiceDate"], errors="coerce").max().date()
else:
    data_min = pd.to_datetime(monthly["YearMonth"].astype(str) + "-01", errors="coerce").min().date()
    data_max = (pd.to_datetime(monthly["YearMonth"].astype(str) + "-01", errors="coerce").max() + pd.offsets.MonthEnd(0)).date()

country_options = []
if invoice_all is not None and "Country" in invoice_all.columns:
    country_options = sorted(invoice_all["Country"].dropna().astype(str).unique().tolist())
elif country is not None and "Country" in country.columns:
    country_options = sorted(country["Country"].dropna().astype(str).unique().tolist())

pages = [
    "01 · Executive Dashboard",
    "02 · Product & Market Basket Analysis",
    "03 · Customer Analytics & Segmentation",
    "04 · Model Evaluation & Business Insights",
]

with st.sidebar:
    st.markdown(
        f"""
        <div style="padding:8px 4px 15px 4px;">
          <div style="font-size:1.5rem;font-weight:800;letter-spacing:.03em;color:{WHITE};">OR<span style="color:{GOLD};">II</span></div>
          <div style="font-size:.72rem;letter-spacing:.12em;color:{SAND};">RETAIL INTELLIGENCE</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    selected_page = st.radio("NAVIGASI", pages, label_visibility="collapsed")
    st.divider()
    st.markdown("**FILTER GLOBAL**")
    st.caption("Tanggal dan negara memfilter analisis transaksi/produk. Pencarian produk berlaku pada halaman 2. RFM dan clustering tetap memakai seluruh histori agar segmentasi pelanggan konsisten.")

    if "global_date_range" not in st.session_state:
        st.session_state["global_date_range"] = (data_min, data_max)
    if "global_country_filter" not in st.session_state:
        st.session_state["global_country_filter"] = []

    if st.button("↺ Reset filter", use_container_width=True):
        st.session_state["global_date_range"] = (data_min, data_max)
        st.session_state["global_country_filter"] = []
        st.session_state["global_product_query"] = ""
        st.session_state["global_metric"] = "Revenue"
        st.rerun()

    date_value = st.date_input(
        "Periode transaksi",
        min_value=data_min,
        max_value=data_max,
        key="global_date_range",
    )
    if isinstance(date_value, (tuple, list)) and len(date_value) == 2:
        selected_date_range = (date_value[0], date_value[1])
    elif isinstance(date_value, (tuple, list)) and len(date_value) == 1:
        selected_date_range = (date_value[0], date_value[0])
    else:
        selected_date_range = (data_min, data_max)

    selected_countries = st.multiselect(
        "Negara",
        options=country_options,
        key="global_country_filter",
        placeholder="Semua negara",
    )
    global_product_query = st.text_input(
        "Pencarian produk global",
        placeholder="Kode atau nama produk (halaman 2)",
        key="global_product_query",
    )
    global_metric = st.selectbox(
        "Metrik default global",
        ["Revenue", "Quantity"],
        index=0,
        key="global_metric",
        help="Menjadi pilihan awal pada dashboard, product analysis, dan sales analysis. Pilihan lokal per halaman tetap dapat diubah.",
    )
    st.divider()
    st.caption("Final Project · Data Mining & Visualisasi")
    st.caption("Dataset: Online Retail II · GBP")

invoice_filtered = filter_by_global(invoice_all, selected_date_range, selected_countries)
product_daily_filtered = product_data_filtered(selected_date_range, selected_countries)

# Granular invoice and product exports are required so date/country filters remain consistent.

if selected_page == pages[0]:
    page_header(
        "Executive Dashboard",
        "Ringkasan performa bisnis, tren sales, dan revenue agar pembaca langsung memahami gambaran besar sebelum masuk ke analisis yang lebih detail.",
    )
    tab_overview, tab_sales = st.tabs(["Overview", "Sales & Revenue"])

    with tab_overview:
        if invoice_filtered is not None:
            summary = invoice_metric_summary(invoice_filtered)
            current_revenue, previous_revenue, revenue_delta = previous_period_comparison(
                invoice_all, selected_date_range[0], selected_date_range[1], selected_countries
            )
        else:
            month_view = monthly.copy()
            if len(selected_date_range) == 2 and "YearMonth" in month_view.columns:
                month_view = month_view[
                    month_view["YearMonth"].astype(str).between(
                        pd.Timestamp(selected_date_range[0]).strftime("%Y-%m"),
                        pd.Timestamp(selected_date_range[1]).strftime("%Y-%m"),
                    )
                ]
            summary = {
                "revenue": float(month_view["Revenue"].sum()),
                "transactions": int(month_view["Invoice_Count"].sum()),
                "quantity": float(month_view["Units_Sold"].sum()),
                "customers": int(rfm["Customer ID"].nunique()),
                "aov": float(month_view["Revenue"].sum() / month_view["Invoice_Count"].sum()) if month_view["Invoice_Count"].sum() else 0.0,
            }
            current_revenue, previous_revenue, revenue_delta = summary["revenue"], 0.0, None

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Revenue", money(summary["revenue"]), delta=percent(revenue_delta) if revenue_delta is not None else None)
        k2.metric("Transactions", integer(summary["transactions"]))
        k3.metric("Products Sold", integer(summary["quantity"]))
        k4.metric("Identified Customers", integer(summary["customers"]))
        k5.metric("Average Order Value", money(summary["aov"]))

        exec_metric_options = ["Revenue", "Transactions", "Quantity"]
        exec_metric_default = exec_metric_options.index(global_metric) if global_metric in exec_metric_options else 0
        metric_label = st.selectbox("Metrik tren", exec_metric_options, index=exec_metric_default, key="exec_metric")
        if invoice_filtered is not None and not invoice_filtered.empty:
            trend = group_invoice_metric(invoice_filtered, "Monthly", metric_label)
            y_title = {"Revenue": "Revenue (GBP)", "Transactions": "Jumlah transaksi", "Quantity": "Unit produk"}[metric_label]
            fig = px.line(
                trend, x="Period", y="Value", markers=True,
                custom_data=["Period", "Value"],
                labels={"Period": "Periode", "Value": y_title},
                color_discrete_sequence=[BLUE],
            )
            chart_state = show_chart(fig, "exec_revenue_trend", selectable=True)
            show_selection_details(chart_state, "Tren bulanan", ["Periode", "Nilai"])
        else:
            trend = monthly.copy()
            fig = px.line(trend, x="YearMonth", y="Revenue", markers=True, custom_data=["YearMonth", "Revenue"], labels={"YearMonth": "Periode", "Revenue": "Revenue (GBP)"}, color_discrete_sequence=[BLUE])
            chart_state = show_chart(fig, "exec_monthly_trend", selectable=True)
            show_selection_details(chart_state, "Tren bulanan", ["Periode", "Revenue"])

        left, right = st.columns([1.35, 1])
        with left:
            section_title("Top 10 Products", "Peringkat berdasarkan nilai pembelian atau jumlah unit terjual pada cakupan data yang tersedia.")
            product_metric = st.radio("Peringkat produk", ["Revenue", "Quantity"], index=0 if global_metric == "Revenue" else 1, horizontal=True, key="exec_product_metric")
            if product_daily_filtered is not None:
                p = product_daily_filtered.groupby(["StockCode", "Description"], dropna=False).agg(
                    Revenue=("Revenue", "sum"), Quantity=("Quantity_Sold", "sum")
                ).reset_index()
            else:
                p = products.copy()
                p["Quantity"] = p["Quantity_Sold"]
            if not p.empty:
                p = p.nlargest(10, product_metric).sort_values(product_metric)
                fig = px.bar(p, x=product_metric, y="Description", orientation="h", color_discrete_sequence=[BLUE], hover_data=["StockCode"], custom_data=["StockCode", "Description", "Revenue", "Quantity"])
                chart_state = show_chart(fig, "exec_top_products", selectable=True)
                show_selection_details(chart_state, "Produk teratas", ["StockCode", "Description", "Revenue", "Quantity"])
            else:
                st.info("Tidak ada produk pada filter yang dipilih.")
        with right:
            section_title("Top Countries by Revenue", "Kontribusi negara terhadap nilai pembelian produk.")
            if invoice_filtered is not None and not invoice_filtered.empty:
                c = invoice_filtered.groupby("Country").agg(Revenue=("Revenue", "sum"), Transactions=("Invoice", "nunique")).reset_index()
            else:
                c = country.copy()
                if selected_countries:
                    c = c[c["Country"].isin(selected_countries)]
            if not c.empty:
                c = c.nlargest(10, "Revenue").sort_values("Revenue")
                fig = px.bar(c, x="Revenue", y="Country", orientation="h", color_discrete_sequence=[GOLD], hover_data=["Transactions"] if "Transactions" in c else None)
                show_chart(fig, "exec_top_countries")
            else:
                st.info("Tidak ada negara pada filter yang dipilih.")

        if invoice_filtered is not None and not invoice_filtered.empty:
            monthly_perf = group_invoice_metric(invoice_filtered, "Monthly", "Revenue")
            if len(monthly_perf) > 1:
                latest = float(monthly_perf.iloc[-1]["Value"])
                prior = float(monthly_perf.iloc[-2]["Value"])
                growth = (latest - prior) / abs(prior) * 100 if prior else np.nan
                insight(
                    f"Revenue pada periode bulanan terakhir yang terlihat adalah {money(latest)}. "
                    + (f"Perubahannya {percent(growth)} dibanding bulan sebelumnya." if pd.notna(growth) else "Tidak tersedia pembanding bulan sebelumnya dengan nilai positif."),
                    "RINGKASAN KINERJA",
                )
            st.caption(f"Cakupan filter: {selected_date_range[0]} sampai {selected_date_range[1]} · {len(invoice_filtered):,} invoice-level records · Metrik global: {global_metric}.")



    with tab_sales:
        if invoice_filtered is None or invoice_filtered.empty:
            st.warning("Analisis rinci memerlukan `invoice_summary.csv`. Jalankan kembali notebook versi dashboard untuk menghasilkan file tersebut.")
            monthly_view = monthly.copy()
            if "YearMonth" in monthly_view:
                monthly_view = monthly_view[monthly_view["YearMonth"].astype(str).between(pd.Timestamp(selected_date_range[0]).strftime("%Y-%m"), pd.Timestamp(selected_date_range[1]).strftime("%Y-%m"))]
            fig = px.line(monthly_view, x="YearMonth", y="Revenue", markers=True, color_discrete_sequence=[BLUE])
            show_chart(fig, "sales_monthly_fallback")
        else:
            top1, top2, top3 = st.columns(3)
            summary = invoice_metric_summary(invoice_filtered)
            _, _, delta = previous_period_comparison(invoice_all, selected_date_range[0], selected_date_range[1], selected_countries)
            top1.metric("Revenue pada filter", money(summary["revenue"]), delta=percent(delta) if delta is not None else None)
            top2.metric("Average Order Value", money(summary["aov"]))
            top3.metric("Jumlah invoice", integer(summary["transactions"]))

            granularity = st.selectbox("Granularity", ["Daily", "Monthly", "Quarterly"], index=1, key="sales_granularity")
            sales_metric_options = ["Revenue", "Quantity", "Transactions"]
            sales_metric_default = sales_metric_options.index(global_metric) if global_metric in sales_metric_options else 0
            metric = st.selectbox("Metrik", sales_metric_options, index=sales_metric_default, key="sales_metric")
            trend = group_invoice_metric(invoice_filtered, granularity, metric)
            if not trend.empty:
                fig = px.line(trend, x="Period", y="Value", markers=True, custom_data=["Period", "Value"], color_discrete_sequence=[BLUE], labels={"Period": granularity, "Value": metric})
                chart_state = show_chart(fig, "sales_period_trend", selectable=True)
                show_selection_details(chart_state, f"Tren {granularity.lower()}", ["Periode", "Nilai"])

            section_title("Monthly & Quarterly Performance", "Ringkasan per bulan dan kuartal dihitung dari invoice-level records yang sudah difilter.")
            c1, c2 = st.columns(2)
            with c1:
                monthly_view = group_invoice_metric(invoice_filtered, "Monthly", "Revenue")
                fig = px.bar(monthly_view, x="Period", y="Value", color_discrete_sequence=[BLUE], labels={"Period": "Bulan", "Value": "Revenue (GBP)"})
                show_chart(fig, "sales_monthly")
            with c2:
                quarterly_view = group_invoice_metric(invoice_filtered, "Quarterly", "Revenue")
                fig = px.bar(quarterly_view, x="Period", y="Value", color_discrete_sequence=[GOLD], labels={"Period": "Kuartal", "Value": "Revenue (GBP)"})
                show_chart(fig, "sales_quarterly")

            section_title("Daily & Hourly Sales Patterns", "Pola waktu dihitung berdasarkan waktu invoice, bukan waktu tiap baris produk.")
            d1, d2 = st.columns(2)
            with d1:
                daily = group_invoice_metric(invoice_filtered, "Daily", "Revenue")
                fig = px.area(daily, x="Period", y="Value", color_discrete_sequence=[BLUE], labels={"Period": "Tanggal", "Value": "Revenue (GBP)"})
                show_chart(fig, "sales_daily_pattern")
            with d2:
                hourly = invoice_filtered.copy()
                hourly["Hour"] = pd.to_datetime(hourly["InvoiceDate"], errors="coerce").dt.hour
                hourly = hourly.groupby("Hour").agg(Transactions=("Invoice", "nunique"), Revenue=("Revenue", "sum")).reset_index()
                fig = px.bar(hourly, x="Hour", y="Transactions", color_discrete_sequence=[GOLD], labels={"Hour": "Jam transaksi", "Transactions": "Jumlah invoice"})
                show_chart(fig, "sales_hourly_pattern")

            section_title("Order Value Distribution", "Distribusi revenue per invoice. Invoice-level revenue dihitung dari total produk dalam satu invoice.")
            fig = px.histogram(invoice_filtered, x="Revenue", nbins=45, marginal="box", color_discrete_sequence=[BLUE], labels={"Revenue": "Nilai invoice (GBP)"})
            show_chart(fig, "sales_order_distribution")

            section_title("Perbandingan Dua Periode", "Pilih rentang tanggal A dan B secara independen. Negara tetap mengikuti filter global; periode tidak harus memiliki durasi yang sama.")
            default_a, default_b = default_comparison_ranges(data_min, data_max, days=90)
            period_col_a, period_col_b = st.columns(2)
            with period_col_a:
                period_a_value = st.date_input(
                    "Periode A",
                    value=default_a,
                    min_value=data_min,
                    max_value=data_max,
                    key="comparison_period_a",
                )
            with period_col_b:
                period_b_value = st.date_input(
                    "Periode B",
                    value=default_b,
                    min_value=data_min,
                    max_value=data_max,
                    key="comparison_period_b",
                )
            period_a = normalize_date_range(period_a_value, default_a)
            period_b = normalize_date_range(period_b_value, default_b)
            summary_a, summary_b = compare_period_summaries(invoice_all, period_a, period_b, selected_countries)
            growth_rows = []
            for metric_key, metric_label, formatter in [
                ("revenue", "Revenue", money),
                ("transactions", "Transactions", integer),
                ("quantity", "Quantity", integer),
                ("aov", "Average Order Value", money),
            ]:
                value_a, value_b = summary_a[metric_key], summary_b[metric_key]
                growth = ((value_a - value_b) / abs(value_b) * 100) if value_b else None
                growth_rows.append({
                    "Metrik": metric_label,
                    "Periode A": formatter(value_a),
                    "Periode B": formatter(value_b),
                    "Perubahan (%)": percent(growth) if growth is not None else "N/A",
                })
            comparison_table = pd.DataFrame(growth_rows)
            st.caption(f"Periode A: {period_a[0]} s.d. {period_a[1]} · Periode B: {period_b[0]} s.d. {period_b[1]}")
            st.dataframe(comparison_table, use_container_width=True, hide_index=True)
            download_csv(comparison_table, "period_comparison.csv", "Unduh perbandingan periode")
            download_csv(invoice_filtered, "invoice_summary_filtered.csv", "Unduh transaksi hasil filter")



elif selected_page == pages[1]:
    page_header(
        "Product & Market Basket Analysis",
        "Menggabungkan analisis performa produk, kontribusi negara, dan Association Rules (Apriori) agar insight produk tidak terpencar.",
    )
    tab_prod, tab_apriori = st.tabs(["Products & Countries", "Market Basket (Apriori)"])

    with tab_prod:
        metric = st.radio("Metrik peringkat", ["Revenue", "Quantity"], index=0 if global_metric == "Revenue" else 1, horizontal=True, key="product_rank_metric")
        top_n = st.slider("Jumlah produk dalam peringkat", min_value=5, max_value=30, value=10, step=1)

        if product_daily_filtered is not None:
            product_view = product_daily_filtered.groupby(["StockCode", "Description"], dropna=False).agg(
                Quantity=("Quantity_Sold", "sum"), Revenue=("Revenue", "sum"), Invoice_Count=("Invoice_Count", "sum")
            ).reset_index()
        else:
            product_view = products.copy()
            product_view["Quantity"] = product_view["Quantity_Sold"]
            product_view["Invoice_Count"] = np.nan

        if not product_view.empty:
            if global_product_query.strip():
                global_mask = product_view["StockCode"].astype(str).str.contains(global_product_query.strip(), case=False, na=False) | product_view["Description"].astype(str).str.contains(global_product_query.strip(), case=False, na=False)
                product_view = product_view[global_mask]
            search = st.text_input("Pencarian tambahan produk", placeholder="Persempit hasil pencarian", key="local_product_search")
            if search.strip():
                mask = product_view["StockCode"].astype(str).str.contains(search, case=False, na=False) | product_view["Description"].astype(str).str.contains(search, case=False, na=False)
                product_view = product_view[mask]

            if product_view.empty:
                st.info("Tidak ada produk yang cocok dengan pencarian atau filter yang dipilih.")
            else:
                left, right = st.columns(2)
                with left:
                    section_title(f"Top {top_n} Products", "Produk dengan kontribusi tertinggi pada metrik yang dipilih.")
                    top_products = product_view.nlargest(top_n, metric).sort_values(metric)
                    fig = px.bar(top_products, x=metric, y="Description", orientation="h", color_discrete_sequence=[BLUE], hover_data=["StockCode"], custom_data=["StockCode", "Description", "Revenue", "Quantity"])
                    chart_state = show_chart(fig, "product_top_n", selectable=True)
                    show_selection_details(chart_state, "Top products", ["StockCode", "Description", "Revenue", "Quantity"])
                with right:
                    section_title(f"Bottom {top_n} Products", "Produk dengan nilai terendah pada cakupan data dan metrik yang dipilih.")
                    bottom_products = product_view.nsmallest(top_n, metric).sort_values(metric)
                    fig = px.bar(bottom_products, x=metric, y="Description", orientation="h", color_discrete_sequence=[SAND], hover_data=["StockCode"], custom_data=["StockCode", "Description", "Revenue", "Quantity"])
                    chart_state = show_chart(fig, "product_bottom_n", selectable=True)
                    show_selection_details(chart_state, "Bottom products", ["StockCode", "Description", "Revenue", "Quantity"])

                section_title("Product Revenue Contribution & Concentration", "Pangsa kontribusi dihitung terhadap total revenue produk pada hasil filter.")
                concentration = product_view.sort_values("Revenue", ascending=False).copy()
                total_rev = concentration["Revenue"].sum()
                concentration["Revenue_Share"] = concentration["Revenue"] / total_rev * 100 if total_rev else 0
                concentration["Cumulative_Share"] = concentration["Revenue_Share"].cumsum()
                concentration["Rank"] = np.arange(1, len(concentration) + 1)
                c1, c2 = st.columns([1.4, 1])
                with c1:
                    fig = go.Figure()
                    fig.add_trace(go.Bar(x=concentration.head(20)["Rank"], y=concentration.head(20)["Revenue_Share"], name="Revenue share", marker_color=BLUE))
                    fig.add_trace(go.Scatter(x=concentration.head(20)["Rank"], y=concentration.head(20)["Cumulative_Share"], name="Cumulative share", yaxis="y2", line=dict(color=GOLD, width=3)))
                    fig.update_layout(yaxis=dict(title="Kontribusi revenue (%)"), yaxis2=dict(title="Kumulatif (%)", overlaying="y", side="right", range=[0, 105]), xaxis_title="Peringkat produk", legend=dict(orientation="h", y=1.12))
                    show_chart(fig, "product_concentration")
                with c2:
                    top_10_share = float(concentration.head(10)["Revenue"].sum() / total_rev * 100) if total_rev else 0
                    top_20_share = float(concentration.head(20)["Revenue"].sum() / total_rev * 100) if total_rev else 0
                    st.metric("Kontribusi Top 10", percent(top_10_share))
                    st.metric("Kontribusi Top 20", percent(top_20_share))
                    insight(f"Sepuluh produk teratas menyumbang {percent(top_10_share)} dari revenue produk pada cakupan filter.", "KONSENTRASI PRODUK")

                section_title("Compare Product Performance", "Pilih beberapa produk untuk membandingkan tren revenue atau quantity.")
                product_options = product_view.sort_values("Revenue", ascending=False)["StockCode"].astype(str).tolist()
                selected_products = st.multiselect("Pilih produk", product_options, default=product_options[: min(3, len(product_options))])
                if len(selected_products) > 6:
                    st.warning("Maksimal enam produk ditampilkan agar grafik tetap terbaca. Enam pilihan pertama digunakan.")
                    selected_products = selected_products[:6]
                compare_metric = st.selectbox("Metrik perbandingan", ["Revenue", "Quantity"], key="compare_product_metric")
                if selected_products:
                    if product_daily_filtered is not None:
                        compare = product_daily_filtered[product_daily_filtered["StockCode"].astype(str).isin(selected_products)].copy()
                        compare["Month"] = compare["Date"].dt.strftime("%Y-%m")
                        compare = compare.groupby(["Month", "StockCode", "Description"]).agg(
                            Revenue=("Revenue", "sum"), Quantity=("Quantity_Sold", "sum")
                        ).reset_index()
                        fig = px.line(compare, x="Month", y=compare_metric, color="StockCode", markers=True, hover_data=["Description"], color_discrete_sequence=PALETTE)
                        show_chart(fig, "product_compare_trend")
                    else:
                        compare = product_view[product_view["StockCode"].astype(str).isin(selected_products)]
                        fig = px.bar(compare, x="StockCode", y=compare_metric, color_discrete_sequence=[BLUE], hover_data=["Description"])
                        show_chart(fig, "product_compare_static")
                download_csv(product_view, "product_performance_filtered.csv", "Unduh performa produk")
        else:
            st.info("Tidak ada produk yang sesuai dengan filter.")

        st.divider()
        section_title("Country Performance", "Revenue dan jumlah transaksi per negara berdasarkan cakupan filter.")
        if invoice_filtered is not None and not invoice_filtered.empty:
            country_view = invoice_filtered.groupby("Country").agg(
                Revenue=("Revenue", "sum"), Transactions=("Invoice", "nunique"), Quantity=("Quantity", "sum")
            ).reset_index()
        else:
            country_view = country.copy()
            if selected_countries:
                country_view = country_view[country_view["Country"].isin(selected_countries)]
            if "Transactions" not in country_view.columns and "Invoice_Count" in country_view.columns:
                country_view = country_view.rename(columns={"Invoice_Count": "Transactions"})
        c1, c2 = st.columns(2)
        with c1:
            top_country = country_view.nlargest(15, "Revenue").sort_values("Revenue") if not country_view.empty else country_view
            fig = px.bar(top_country, x="Revenue", y="Country", orientation="h", color_discrete_sequence=[GOLD])
            show_chart(fig, "country_revenue")
        with c2:
            if not country_view.empty and "Transactions" in country_view.columns:
                fig = px.treemap(country_view.nlargest(20, "Transactions"), path=["Country"], values="Transactions", color="Revenue", color_continuous_scale=[[0, SAND], [1, NAVY]])
                show_chart(fig, "country_transaction_distribution")
            else:
                st.info("Distribusi transaksi per negara belum tersedia.")
        download_csv(country_view, "country_performance_filtered.csv", "Unduh performa negara")


        with st.expander("Audit klasifikasi StockCode", expanded=False):
            stock_summary = DATA["stockcode_summary"]
            stock_audit = DATA["stockcode_audit"]
            if stock_summary is not None:
                st.dataframe(stock_summary, use_container_width=True, hide_index=True)
            if stock_audit is not None and not stock_audit.empty:
                if "StockCode_Type" in stock_audit.columns:
                    cats = sorted(stock_audit["StockCode_Type"].dropna().astype(str).unique())
                    chosen = st.multiselect("Kategori StockCode", cats, default=["Unclassified"] if "Unclassified" in cats else [], key="stockcode_cat_filter")
                    if chosen:
                        stock_audit = stock_audit[stock_audit["StockCode_Type"].isin(chosen)]
                st.dataframe(stock_audit, use_container_width=True, hide_index=True)
                download_csv(stock_audit, "stockcode_audit_filtered.csv", "Unduh audit StockCode")
            else:
                st.info("File stockcode_audit.csv belum tersedia.")



    with tab_apriori:
        section_title("Association Rules (Apriori)", "Analisis ini menampilkan hubungan antarproduk berdasarkan support, confidence, dan lift.")
        with st.expander("Analisis tambahan: Association Rules (Apriori)", expanded=False):
            rules = DATA["rules"]
            if rules is None or rules.empty:
                st.info("Hasil Apriori belum tersedia. Jalankan bagian Apriori pada notebook dan ekspor `association_rules.csv` untuk menampilkan aturan asosiasi.")
            elif {"antecedents", "consequents", "support", "confidence", "lift"}.issubset(rules.columns):
                r = rules.copy()
                for col in ["support", "confidence", "lift"]:
                    r[col] = pd.to_numeric(r[col], errors="coerce")
                min_conf = st.slider("Minimum confidence", 0.0, 1.0, 0.30, 0.05, key="apriori_min_conf")
                min_lift = st.number_input("Minimum lift", min_value=0.0, value=1.0, step=0.1, key="apriori_min_lift")
                r = r[(r["confidence"] >= min_conf) & (r["lift"] >= min_lift)].sort_values(["lift", "confidence", "support"], ascending=False)
                st.metric("Aturan yang memenuhi filter", integer(len(r)))
                st.dataframe(r.head(100), use_container_width=True, hide_index=True)
                if not r.empty:
                    fig = px.scatter(r, x="support", y="confidence", size="lift", hover_data=["antecedents", "consequents"], color_discrete_sequence=[BLUE])
                    show_chart(fig, "apriori_rules_scatter")
                download_csv(r, "association_rules_filtered.csv", "Unduh aturan asosiasi")
                st.caption("Lift > 1 menunjukkan asosiasi positif, bukan hubungan sebab-akibat.")
            else:
                st.warning("Format kolom association_rules.csv belum sesuai.")


elif selected_page == pages[2]:
    page_header(
        "Customer Analytics & Segmentation",
        "Menggabungkan RFM, eksplorasi pelanggan, dan K-Means Clustering agar alur analisis pelanggan lebih ringkas dan tidak bertele-tele.",
    )
    tab_rfm, tab_kmeans = st.tabs(["RFM & Customer Analytics", "K-Means Segmentation"])

    with tab_rfm:
        customer_view = rfm.dropna(subset=["Customer ID", "Recency", "Frequency", "Monetary"]).copy()
        if selected_countries and "Country" in customer_view.columns:
            customer_view = customer_view[customer_view["Country"].isin(selected_countries)]
        elif selected_countries and "Country" not in customer_view.columns:
            st.info("Kolom Country belum tersedia pada file RFM. Jalankan ulang notebook versi terbaru agar filter negara pelanggan dapat digunakan.")

        if customer_view.empty:
            st.warning("Tidak ada pelanggan dengan Customer ID valid pada filter yang dipilih.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Identified Customers", integer(customer_view["Customer ID"].nunique()))
            c2.metric("Median Recency", f"{customer_view['Recency'].median():,.0f} hari")
            c3.metric("Median Frequency", f"{customer_view['Frequency'].median():,.0f} invoice")
            c4.metric("Median Historical Monetary", money(customer_view["Monetary"].median()))

            section_title("RFM Distribution", "Monetary merupakan akumulasi pembelian historis, bukan prediksi nilai pelanggan masa depan.")
            metric_choice = st.selectbox("Pilih metrik RFM", ["Recency", "Frequency", "Monetary"], key="rfm_metric_selector")
            fig = px.histogram(customer_view, x=metric_choice, nbins=45, marginal="box", color_discrete_sequence=[BLUE], labels={metric_choice: metric_choice})
            show_chart(fig, "rfm_selected_distribution")

            d1, d2, d3 = st.columns(3)
            for col, metric_name, color, key in [
                (d1, "Recency", BLUE, "rfm_recency_hist"),
                (d2, "Frequency", GOLD, "rfm_frequency_hist"),
                (d3, "Monetary", SLATE, "rfm_monetary_hist"),
            ]:
                with col:
                    fig = px.histogram(customer_view, x=metric_name, nbins=35, color_discrete_sequence=[color], title=f"Distribusi {metric_name}")
                    show_chart(fig, key)

            section_title("Customer Segmentation", "Cluster pada halaman ini menggunakan label K-Means hasil notebook. Label cluster adalah identitas teknis, bukan urutan kualitas pelanggan.")
            if "Cluster" in customer_view.columns:
                cluster_options = sorted(customer_view["Cluster"].dropna().unique().tolist())
                chosen_clusters = st.multiselect("Filter cluster", cluster_options, default=cluster_options, format_func=lambda x: f"Cluster {int(x)}", key="rfm_segment_filter")
                customer_view = customer_view[customer_view["Cluster"].isin(chosen_clusters)]
                if not customer_view.empty:
                    fig = px.scatter(customer_view, x="Recency", y="Monetary", size="Frequency", color=customer_view["Cluster"].astype(str), hover_data=["Customer ID", "Frequency", "Country"] if "Country" in customer_view.columns else ["Customer ID", "Frequency"], color_discrete_sequence=PALETTE, labels={"color": "Cluster"})
                    show_chart(fig, "rfm_segment_scatter")
                    profile = cluster_profile_from_labels(customer_view, "Cluster")
                    st.dataframe(profile, use_container_width=True, hide_index=True)

            section_title("Customer Contribution Analysis", "Kontribusi Monetary dihitung dari nilai pembelian historis setiap pelanggan yang teridentifikasi.")
            contribution = customer_view.sort_values("Monetary", ascending=False).copy()
            total_monetary = contribution["Monetary"].sum()
            contribution["Revenue_Share"] = contribution["Monetary"] / total_monetary * 100 if total_monetary else 0
            contribution["Cumulative_Share"] = contribution["Revenue_Share"].cumsum()
            top_10_pct_n = max(1, int(np.ceil(len(contribution) * 0.10)))
            top_10_pct_share = float(contribution.head(top_10_pct_n)["Revenue_Share"].sum()) if total_monetary else 0
            st.metric("Kontribusi 10% pelanggan teratas", percent(top_10_pct_share))
            fig = go.Figure()
            fig.add_trace(go.Bar(x=np.arange(1, min(30, len(contribution)) + 1), y=contribution.head(30)["Revenue_Share"], name="Share per customer", marker_color=BLUE))
            fig.add_trace(go.Scatter(x=np.arange(1, min(30, len(contribution)) + 1), y=contribution.head(30)["Cumulative_Share"], name="Cumulative share", yaxis="y2", line=dict(color=GOLD, width=3)))
            fig.update_layout(yaxis=dict(title="Kontribusi (%)"), yaxis2=dict(title="Kumulatif (%)", overlaying="y", side="right", range=[0, 105]), xaxis_title="Peringkat pelanggan", legend=dict(orientation="h", y=1.12))
            show_chart(fig, "customer_contribution")

            section_title("Customer Explorer", "Cari Customer ID dan unduh tabel pelanggan sesuai filter.")
            search_customer = st.text_input("Cari Customer ID", placeholder="Masukkan ID pelanggan", key="customer_search")
            explorer = customer_view.copy()
            if search_customer.strip():
                explorer = explorer[explorer["Customer ID"].astype(str).str.contains(search_customer.strip(), na=False)]
            st.dataframe(explorer, use_container_width=True, hide_index=True, height=360)
            download_csv(explorer, "customer_rfm_filtered.csv", "Unduh data RFM")
            st.caption("CLV proxy yang ditampilkan adalah Monetary historis kumulatif. Nilai ini bukan estimasi probabilistik lifetime value.")


    with tab_kmeans:
        available_features = [c for c in ["Recency", "Frequency", "Monetary"] if c in rfm.columns]
        default_k = best_k_from_saved()
        fcol, kcol = st.columns([2, 1])
        with fcol:
            chosen_features = st.multiselect("Fitur clustering", available_features, default=available_features, key="km_features")
        with kcol:
            k_value = st.selectbox("Jumlah cluster (K)", list(range(2, min(8, len(rfm) - 1) + 1)), index=min(max(default_k - 2, 0), min(6, len(rfm) - 2)), key="km_k")

        if len(chosen_features) < 2:
            st.warning("Pilih minimal dua fitur RFM agar visualisasi dua dimensi dapat ditampilkan.")
        else:
            with st.spinner("Menghitung K-Means dari data RFM aktual..."):
                km_data, km_metrics, km_profile = fit_kmeans_cached(rfm, tuple(chosen_features), int(k_value))
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Silhouette Score", f"{km_metrics['Silhouette Score']:.4f}")
            m2.metric("Davies-Bouldin", f"{km_metrics['Davies-Bouldin Index']:.4f}")
            m3.metric("Calinski-Harabasz", f"{km_metrics['Calinski-Harabasz Index']:,.2f}")
            m4.metric("Pelanggan", integer(km_metrics["Jumlah Pelanggan"]))

            if tuple(chosen_features) == tuple(available_features) and DATA["k_selection"] is not None and not DATA["k_selection"].empty:
                evaluation = DATA["k_selection"].copy()
            else:
                with st.spinner("Mengevaluasi kandidat K pada fitur terpilih..."):
                    evaluation = evaluate_kmeans_cached(rfm, tuple(chosen_features))
            evaluation_sample_size = (
                int(pd.to_numeric(evaluation["silhouette_sample_size"], errors="coerce").max())
                if "silhouette_sample_size" in evaluation.columns and evaluation["silhouette_sample_size"].notna().any()
                else min(5000, len(rfm))
            )
            section_title("Elbow Method & Model Evaluation", f"Evaluasi menggunakan transformasi log1p dan StandardScaler. Silhouette kandidat K dihitung pada sampel deterministik maksimal {evaluation_sample_size:,} pelanggan. Metrik konfigurasi K terpilih ditampilkan terpisah di atas.")
            if not evaluation.empty:
                e1, e2 = st.columns(2)
                with e1:
                    fig = px.line(evaluation, x="k", y="inertia", markers=True, color_discrete_sequence=[BLUE], labels={"k": "Jumlah cluster (K)", "inertia": "Inertia"})
                    show_chart(fig, "km_elbow")
                with e2:
                    fig = px.line(evaluation, x="k", y="silhouette", markers=True, color_discrete_sequence=[GOLD], labels={"k": "Jumlah cluster (K)", "silhouette": "Silhouette Score"})
                    show_chart(fig, "km_silhouette")
                st.dataframe(evaluation, use_container_width=True, hide_index=True)

            section_title("Cluster Visualization", "Pilih PCA 2D atau pasangan fitur RFM. Warna merepresentasikan label cluster dari model yang sedang dipilih.")
            visualization = st.radio("Jenis visualisasi", ["PCA 2D", "Feature Pair"], horizontal=True, key="km_visualization")
            if visualization == "PCA 2D":
                fig = px.scatter(km_data, x="PC1", y="PC2", color=km_data["Cluster_Model"].astype(str), hover_data=["Customer ID", "Recency", "Frequency", "Monetary"], custom_data=["Customer ID", "Recency", "Frequency", "Monetary", "Cluster_Model"], color_discrete_sequence=PALETTE, labels={"color": "Cluster", "PC1": "Principal Component 1", "PC2": "Principal Component 2"})
            else:
                x_feature = st.selectbox("Sumbu X", chosen_features, index=0, key="km_x_feature")
                y_options = [x for x in chosen_features if x != x_feature]
                y_feature = st.selectbox("Sumbu Y", y_options, index=0, key="km_y_feature")
                fig = px.scatter(km_data, x=x_feature, y=y_feature, color=km_data["Cluster_Model"].astype(str), hover_data=["Customer ID", "Recency", "Frequency", "Monetary"], custom_data=["Customer ID", "Recency", "Frequency", "Monetary", "Cluster_Model"], color_discrete_sequence=PALETTE, labels={"color": "Cluster"})
            chart_state = show_chart(fig, "km_cluster_scatter", selectable=True)
            show_selection_details(chart_state, "Pelanggan terpilih pada K-Means", ["Customer ID", "Recency", "Frequency", "Monetary", "Cluster"])

            section_title("Cluster Distribution & Profiling", "Median RFM digunakan untuk membaca karakteristik segmen; rata-rata ditampilkan sebagai informasi tambahan.")
            c1, c2 = st.columns([1, 1.5])
            with c1:
                counts = km_data["Cluster_Model"].value_counts().sort_index().rename_axis("Cluster").reset_index(name="Customer_Count")
                fig = px.pie(counts, names=counts["Cluster"].astype(str), values="Customer_Count", hole=.58, color_discrete_sequence=PALETTE)
                show_chart(fig, "km_cluster_distribution")
            with c2:
                st.dataframe(km_profile, use_container_width=True, hide_index=True)

            section_title("Cluster Detail Explorer")
            cluster_pick = st.selectbox("Pilih cluster", sorted(km_data["Cluster_Model"].unique().tolist()), format_func=lambda x: f"Cluster {int(x)}", key="km_cluster_detail")
            detail = km_data[km_data["Cluster_Model"] == cluster_pick].copy()
            st.metric("Pelanggan dalam cluster", integer(len(detail)))
            st.dataframe(detail[["Customer ID", *available_features] + (["Country"] if "Country" in detail.columns else [])], use_container_width=True, hide_index=True, height=300)
            download_csv(km_data, "kmeans_customer_clusters.csv", "Unduh hasil K-Means")
            st.caption("Model dihitung ulang berdasarkan fitur dan K yang dipilih. Ini bukan data simulasi; inputnya adalah file RFM hasil notebook.")


elif selected_page == pages[3]:
    page_header(
        "Model Evaluation & Business Insights",
        "Halaman ini memusatkan evaluasi model, Hierarchical Clustering sebagai pembanding, dan insight akhir agar metodologi tetap kuat namun presentasinya tetap singkat.",
    )
    tab_hc, tab_compare = st.tabs(["Hierarchical Clustering", "Model Comparison & Insights"])

    with tab_hc:
        available_features = [c for c in ["Recency", "Frequency", "Monetary"] if c in rfm.columns]
        fcol, lcol, kcol = st.columns([1.7, 1, 1])
        with fcol:
            chosen_features = st.multiselect("Fitur clustering", available_features, default=available_features, key="hc_features")
        with lcol:
            linkage_method = st.selectbox("Linkage method", ["ward", "complete", "average"], index=0, key="hc_linkage")
        with kcol:
            k_value = st.selectbox("Jumlah cluster", list(range(2, min(8, len(rfm) - 1) + 1)), index=0, key="hc_k")

        metric_options = ["euclidean"] if linkage_method == "ward" else ["euclidean", "cityblock", "cosine"]
        distance_metric = st.selectbox("Distance metric", metric_options, index=0, key="hc_metric", help="Ward hanya valid menggunakan Euclidean distance.")

        if len(chosen_features) < 2:
            st.warning("Pilih minimal dua fitur RFM.")
        else:
            with st.spinner("Membangun hierarchical clustering dan dendrogram..."):
                hc_data, hc_metrics, hc_profile, dendro = fit_hierarchical_cached(
                    rfm, tuple(chosen_features), int(k_value), linkage_method, distance_metric
                )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Silhouette Score", f"{hc_metrics['Silhouette Score']:.4f}")
            m2.metric("Davies-Bouldin", f"{hc_metrics['Davies-Bouldin Index']:.4f}")
            m3.metric("Calinski-Harabasz", f"{hc_metrics['Calinski-Harabasz Index']:,.2f}")
            m4.metric("Pelanggan dalam sampel", integer(hc_metrics["Jumlah Pelanggan dalam Sampel"]))
            st.caption(f"Hierarchical Clustering dihitung pada {integer(hc_metrics['Jumlah Pelanggan dalam Sampel'])} pelanggan dari {integer(len(rfm))} pelanggan RFM ({percent(hc_metrics['Cakupan Sampel (%)'])}). Sampel deterministik menggunakan random_state=42 untuk menjaga performa aplikasi.")

            section_title("Dendrogram", "Dendrogram ditampilkan dalam bentuk truncated tree (32 cabang terakhir) agar struktur hierarki terbaca.")
            fig = go.Figure()
            for xs, ys in zip(dendro.get("icoord", []), dendro.get("dcoord", [])):
                fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=BLUE, width=1.25), hoverinfo="skip", showlegend=False))
            fig.update_layout(xaxis_title="Kelompok / observasi", yaxis_title="Jarak penggabungan (linkage distance)", height=480)
            show_chart(fig, "hc_dendrogram")

            section_title("Cluster Visualization", "PCA 2D dihitung dari fitur RFM yang dipilih setelah transformasi log dan standardisasi.")
            view_type = st.radio("Visualisasi", ["PCA 2D", "Recency vs Monetary", "Frequency vs Monetary"], horizontal=True, key="hc_visualization")
            if view_type == "PCA 2D":
                x_col, y_col = "PC1", "PC2"
                labels = {"PC1": "Principal Component 1", "PC2": "Principal Component 2"}
            elif view_type == "Recency vs Monetary":
                x_col, y_col = "Recency", "Monetary"
                labels = {"Recency": "Recency (hari)", "Monetary": "Monetary (GBP)"}
            else:
                x_col, y_col = "Frequency", "Monetary"
                labels = {"Frequency": "Frequency (invoice)", "Monetary": "Monetary (GBP)"}
            fig = px.scatter(hc_data, x=x_col, y=y_col, color=hc_data["Cluster_Hierarchical"].astype(str), hover_data=["Customer ID", "Recency", "Frequency", "Monetary"], custom_data=["Customer ID", "Recency", "Frequency", "Monetary", "Cluster_Hierarchical"], color_discrete_sequence=PALETTE, labels={"color": "Cluster", **labels})
            chart_state = show_chart(fig, "hc_cluster_scatter", selectable=True)
            show_selection_details(chart_state, "Pelanggan terpilih pada Hierarchical Clustering", ["Customer ID", "Recency", "Frequency", "Monetary", "Cluster"])

            section_title("Cluster Distribution & Profiling")
            c1, c2 = st.columns([1, 1.5])
            with c1:
                counts = hc_data["Cluster_Hierarchical"].value_counts().sort_index().rename_axis("Cluster").reset_index(name="Customer_Count")
                fig = px.pie(counts, names=counts["Cluster"].astype(str), values="Customer_Count", hole=.58, color_discrete_sequence=PALETTE)
                show_chart(fig, "hc_cluster_distribution")
            with c2:
                st.dataframe(hc_profile, use_container_width=True, hide_index=True)

            section_title("Cluster Detail Explorer")
            cluster_pick = st.selectbox("Pilih cluster", sorted(hc_data["Cluster_Hierarchical"].unique().tolist()), format_func=lambda x: f"Cluster {int(x)}", key="hc_cluster_detail")
            detail = hc_data[hc_data["Cluster_Hierarchical"] == cluster_pick].copy()
            st.metric("Pelanggan dalam cluster", integer(len(detail)))
            st.dataframe(detail[["Customer ID", *available_features] + (["Country"] if "Country" in detail.columns else [])], use_container_width=True, hide_index=True, height=300)
            download_csv(hc_data, "hierarchical_customer_clusters.csv", "Unduh hasil Hierarchical Clustering")
            st.caption("Parameter linkage, distance metric, K, dan fitur digunakan untuk menghitung ulang model. Ward dibatasi pada Euclidean distance sesuai definisi algoritmanya.")



    with tab_compare:
        available_features = [c for c in ["Recency", "Frequency", "Monetary"] if c in rfm.columns]
        f1, f2, f3 = st.columns([1.6, 1, 1])
        with f1:
            chosen_features = st.multiselect("Fitur pembanding", available_features, default=available_features, key="cmp_features")
        with f2:
            k_value = st.selectbox("Jumlah cluster untuk kedua model", list(range(2, min(8, len(rfm) - 1) + 1)), index=0, key="cmp_k")
        with f3:
            linkage_method = st.selectbox("Hierarchical linkage", ["ward", "complete", "average"], key="cmp_linkage")
        metric_options = ["euclidean"] if linkage_method == "ward" else ["euclidean", "cityblock", "cosine"]
        distance_metric = st.selectbox("Distance metric", metric_options, key="cmp_metric")

        if len(chosen_features) < 2:
            st.warning("Pilih minimal dua fitur RFM untuk membandingkan model.")
        else:
            with st.spinner("Menghitung kedua model pada sampel pelanggan yang sama..."):
                cmp_data, cmp_metrics, cmp_profiles = compare_models_cached(
                    rfm, tuple(chosen_features), int(k_value), linkage_method, distance_metric
                )
            st.caption(f"Perbandingan menggunakan {integer(len(cmp_data))} pelanggan yang sama dari total {integer(len(rfm))} pelanggan RFM. Sampling deterministik (random_state=42).")

            section_title("Model Evaluation Comparison", "Silhouette lebih tinggi umumnya lebih baik; Davies-Bouldin lebih rendah umumnya lebih baik; Calinski-Harabasz lebih tinggi umumnya lebih baik. Interpretasi tetap mempertimbangkan bentuk dan ukuran cluster.")
            metric_cols = st.columns(3)
            metric_specs = [
                ("Silhouette Score", "higher"),
                ("Davies-Bouldin Index", "lower"),
                ("Calinski-Harabasz Index", "higher"),
            ]
            wins = {"K-Means": 0, "Hierarchical": 0}
            for col, (metric_name, direction) in zip(metric_cols, metric_specs):
                vals = cmp_metrics.set_index("Model")[metric_name]
                km_value, hc_value = float(vals["K-Means"]), float(vals["Hierarchical"])
                if np.isfinite(km_value) and np.isfinite(hc_value):
                    if (direction == "higher" and km_value > hc_value) or (direction == "lower" and km_value < hc_value):
                        wins["K-Means"] += 1
                    elif (direction == "higher" and hc_value > km_value) or (direction == "lower" and hc_value < km_value):
                        wins["Hierarchical"] += 1
                with col:
                    st.metric(metric_name, f"{km_value:.4f}" if np.isfinite(km_value) else "N/A", help=f"Hierarchical: {hc_value:.4f}" if np.isfinite(hc_value) else "Hierarchical: N/A")
                    st.caption(f"Hierarchical: {hc_value:,.4f}" if np.isfinite(hc_value) else "Hierarchical: N/A")

            st.dataframe(cmp_metrics, use_container_width=True, hide_index=True)
            fig = px.bar(cmp_metrics.melt(id_vars="Model", value_vars=["Silhouette Score", "Davies-Bouldin Index", "Calinski-Harabasz Index"], var_name="Metric", value_name="Score"), x="Metric", y="Score", color="Model", barmode="group", color_discrete_map={"K-Means": BLUE, "Hierarchical": GOLD})
            show_chart(fig, "model_metric_comparison")

            section_title("Cluster Size Comparison", "Ukuran cluster dihitung dari pelanggan yang sama untuk kedua algoritma.")
            size_rows = []
            for label_col, model_name in [("KMeans_Cluster", "K-Means"), ("Hierarchical_Cluster", "Hierarchical")]:
                counts = cmp_data[label_col].value_counts().sort_index()
                for cluster_id, count in counts.items():
                    size_rows.append({"Model": model_name, "Cluster": str(cluster_id), "Customers": int(count)})
            size_df = pd.DataFrame(size_rows)
            fig = px.bar(size_df, x="Cluster", y="Customers", color="Model", barmode="group", color_discrete_map={"K-Means": BLUE, "Hierarchical": GOLD})
            show_chart(fig, "model_cluster_sizes")

            section_title("Cluster Profile Comparison", "Profil median RFM membantu melihat apakah model membentuk kelompok pelanggan yang dapat ditindaklanjuti.")
            st.dataframe(cmp_profiles, use_container_width=True, hide_index=True)
            model_to_show = st.selectbox("Tampilkan profil model", ["K-Means", "Hierarchical"], key="cmp_profile_model")
            selected_profile = cmp_profiles[cmp_profiles["Model"] == model_to_show].copy()
            fig = px.scatter(selected_profile, x="Recency_Median", y="Monetary_Median", size="Customer_Count", color=selected_profile["Cluster"].astype(str), hover_data=["Frequency_Median", "Customer_Share_Percent"], color_discrete_sequence=PALETTE, labels={"Recency_Median": "Median Recency (hari)", "Monetary_Median": "Median Monetary (GBP)", "color": "Cluster"})
            show_chart(fig, "model_profile_scatter")

            # Model winner is calculated only from finite metrics; ties are reported transparently.
            if wins["K-Means"] > wins["Hierarchical"]:
                recommendation = "K-Means unggul pada lebih banyak metrik evaluasi yang valid untuk konfigurasi ini."
                preferred_model = "K-Means"
            elif wins["Hierarchical"] > wins["K-Means"]:
                recommendation = "Hierarchical Clustering unggul pada lebih banyak metrik evaluasi yang valid untuk konfigurasi ini."
                preferred_model = "Hierarchical"
            else:
                recommendation = "Belum ada model yang unggul secara mayoritas. Pilih model sumber profil bisnis dan pertimbangkan interpretabilitas serta ukuran cluster."
                preferred_model = None
            insight(recommendation, "MODEL RECOMMENDATION")
            st.caption(f"Keunggulan metrik valid: K-Means {wins['K-Means']}; Hierarchical {wins['Hierarchical']}. Metrik yang tidak terdefinisi (NaN) tidak dihitung sebagai kemenangan.")

            default_business_model = preferred_model or "K-Means"
            business_model = st.selectbox(
                "Model sumber rekomendasi bisnis",
                ["K-Means", "Hierarchical"],
                index=0 if default_business_model == "K-Means" else 1,
                key="business_recommendation_model",
                help="Profil cluster dan rekomendasi di bawah akan mengikuti model yang dipilih.",
            )
            section_title("Business Recommendations", f"Rekomendasi dibentuk dari profil median RFM model {business_model} pada sampel pelanggan pembanding yang sama.")
            business_profile = cmp_profiles[cmp_profiles["Model"] == business_model].copy()
            if not business_profile.empty:
                high_value = business_profile.loc[business_profile["Monetary_Median"].idxmax()]
                high_frequency = business_profile.loc[business_profile["Frequency_Median"].idxmax()]
                lapsed = business_profile.loc[business_profile["Recency_Median"].idxmax()]
                overall_monetary = float(cmp_data["Monetary"].median())
                overall_frequency = float(cmp_data["Frequency"].median())
                overall_recency = float(cmp_data["Recency"].median())

                if high_value["Recency_Median"] <= overall_recency:
                    rec_text = (
                        f"Cluster {int(high_value['Cluster'])} memiliki median Monetary tertinggi "
                        f"({money(high_value['Monetary_Median'])}) dan median Recency "
                        f"{high_value['Recency_Median']:.0f} hari. Prioritaskan retensi, program loyalitas, "
                        "dan penawaran eksklusif yang menjaga frekuensi pembelian."
                    )
                else:
                    rec_text = (
                        f"Cluster {int(high_value['Cluster'])} memiliki median Monetary tertinggi "
                        f"({money(high_value['Monetary_Median'])}), tetapi median Recency "
                        f"{high_value['Recency_Median']:.0f} hari lebih tinggi dari median keseluruhan. "
                        "Prioritaskan win-back bernilai tinggi sebelum kampanye loyalitas reguler."
                    )
                insight(rec_text, "RETENSI PELANGGAN BERNILAI TINGGI")

                if high_frequency["Monetary_Median"] < overall_monetary:
                    insight(
                        f"Cluster {int(high_frequency['Cluster'])} memiliki median Frequency tertinggi "
                        f"({high_frequency['Frequency_Median']:.0f} invoice), tetapi median Monetary "
                        f"({money(high_frequency['Monetary_Median'])}) di bawah median keseluruhan. "
                        "Uji cross-selling atau bundling untuk meningkatkan nilai keranjang.",
                        "PENINGKATAN NILAI KERANJANG",
                    )
                else:
                    insight(
                        f"Cluster {int(high_frequency['Cluster'])} memiliki median Frequency tertinggi "
                        f"({high_frequency['Frequency_Median']:.0f} invoice) dan Monetary "
                        f"({money(high_frequency['Monetary_Median'])}). Pertahankan pengalaman belanja "
                        "dan pantau konsistensi pembelian ulang.",
                        "PEMBELIAN BERULANG",
                    )

                if lapsed["Recency_Median"] > overall_recency and lapsed["Frequency_Median"] <= overall_frequency:
                    insight(
                        f"Cluster {int(lapsed['Cluster'])} memiliki median Recency tertinggi "
                        f"({lapsed['Recency_Median']:.0f} hari) dan Frequency relatif rendah. "
                        "Uji kampanye reaktivasi dengan penawaran yang relevan, lalu ukur respons aktual.",
                        "REAKTIVASI PELANGGAN",
                    )
                else:
                    insight(
                        f"Cluster {int(lapsed['Cluster'])} memiliki median Recency tertinggi "
                        f"({lapsed['Recency_Median']:.0f} hari). Periksa penyebab jeda transaksi "
                        "sebelum menetapkan insentif reaktivasi.",
                        "PEMANTAUAN RISIKO CHURN",
                    )

            export_cmp = cmp_data.copy()
            download_csv(export_cmp, "model_comparison_customer_labels.csv", "Unduh label perbandingan model")
            download_csv(cmp_metrics, "model_comparison_metrics.csv", "Unduh metrik perbandingan")


st.divider()
footer_left, footer_right = st.columns([2, 1])
with footer_left:
    st.caption("ONLINE RETAIL II · FINAL PROJECT DATA MINING & VISUALISASI")
with footer_right:
    st.caption("Analisis produk menggunakan StockCode terverifikasi · Nilai dalam GBP")

with st.expander("Informasi cakupan data dan metodologi", expanded=False):
    st.write("**Sumber data:** file CSV hasil preprocessing dan pemodelan pada notebook Online Retail II.")
    st.write("**Analisis transaksi:** invoice tanpa Customer ID tetap dihitung pada analisis penjualan, produk, negara, dan basket sesuai kebutuhan. Analisis RFM hanya menggunakan Customer ID valid.")
    st.write("**Monetary:** total nilai pembelian historis produk (Quantity × Price), bukan prediksi CLV masa depan.")
    st.write("**Hierarchical Clustering:** memakai sampel deterministik maksimal 3.000 pelanggan karena kompleksitas komputasi hierarki meningkat secara kuadratik terhadap jumlah observasi.")
    st.write("**Model comparison:** kedua algoritma dievaluasi pada sampel pelanggan yang sama, fitur yang sama, dan jumlah cluster yang sama.")
