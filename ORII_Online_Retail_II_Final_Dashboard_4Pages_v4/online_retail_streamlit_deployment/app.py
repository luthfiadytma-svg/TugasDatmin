from __future__ import annotations

from pathlib import Path
from html import escape
import ast
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================================
# 1. APP CONFIGURATION & DESIGN SYSTEM
# ============================================================================

st.set_page_config(
    page_title="Online Retail II | Retail Intelligence Dashboard",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
SEARCH_DIRS = [BASE_DIR, BASE_DIR / "output", BASE_DIR / "data"]

# Palette supplied and approved by the user.
MIDNIGHT_NAVY = "#172B4D"
DEEP_BLUE = "#24476B"
STEEL_BLUE = "#527A9B"
VIBRANT_ORANGE = "#F28C28"
SOFT_ORANGE = "#F7B267"
LIGHT_BLUE = "#EAF1F8"
OFF_WHITE = "#F7F9FC"
PURE_WHITE = "#FFFFFF"
SLATE_GRAY = "#64748B"
SOFT_BORDER = "#E2E8F0"
CHART_COLORS = [MIDNIGHT_NAVY, DEEP_BLUE, STEEL_BLUE, VIBRANT_ORANGE, SOFT_ORANGE, "#8EA8BF"]

CLUSTER_NAMES = {
    0: "Pelanggan Berisiko",
    1: "Pembeli Satu Kali",
    2: "Pelanggan Setia",
    3: "Pelanggan Potensial",
}
CLUSTER_ACTIONS = {
    0: "Lakukan kampanye reaktivasi yang terarah. Gunakan riwayat produk dan nilai pembelian sebelumnya untuk menyusun penawaran yang relevan.",
    1: "Dorong pembelian kedua melalui pengingat, rekomendasi produk terkait, atau insentif pembelian ulang dengan biaya akuisisi yang terkendali.",
    2: "Pertahankan hubungan melalui program loyalitas, layanan prioritas, penawaran eksklusif, dan cross-selling yang relevan.",
    3: "Tingkatkan frekuensi dan nilai transaksi melalui rekomendasi produk pelengkap, bundling, serta kampanye pembelian berulang.",
}
CLUSTER_COLORS = {
    0: STEEL_BLUE,
    1: SOFT_ORANGE,
    2: MIDNIGHT_NAVY,
    3: DEEP_BLUE,
}

st.markdown(
    f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600;700&family=Nunito:wght@400;500;600;700;800;900&display=swap');
      :root {{
        --midnight: {MIDNIGHT_NAVY}; --deep: {DEEP_BLUE}; --steel: {STEEL_BLUE};
        --orange: {VIBRANT_ORANGE}; --soft-orange: {SOFT_ORANGE};
        --light-blue: {LIGHT_BLUE}; --off-white: {OFF_WHITE};
        --slate: {SLATE_GRAY}; --border: {SOFT_BORDER};
      }}
      @keyframes floatIn {{
        from {{ opacity: 0; transform: translateY(13px); }}
        to {{ opacity: 1; transform: translateY(0); }}
      }}
      html, body, [class*="css"] {{ font-family: 'Nunito', sans-serif; }}
      .stApp {{ background: {OFF_WHITE}; color: {MIDNIGHT_NAVY}; }}
      [data-testid="stHeader"] {{ background: rgba(247,249,252,.94); }}
      [data-testid="stSidebar"] {{ background: {MIDNIGHT_NAVY}; border-right: 1px solid rgba(255,255,255,.10); }}
      [data-testid="stSidebar"] * {{ color: {PURE_WHITE}; }}
      [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{ color: {LIGHT_BLUE} !important; }}
      [data-testid="stSidebar"] hr {{ border-color: rgba(234,241,248,.24); }}
      [data-testid="stSidebar"] div[role="radiogroup"] > label {{
        background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.12);
        border-radius: 9999px; padding: .60rem .90rem; margin: .28rem 0;
      }}
      [data-testid="stSidebar"] div[role="radiogroup"] label p {{ font-size: 1.02rem !important; font-weight: 800 !important; }}
      [data-testid="stSidebar"] .stCaption, [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{ font-size: .94rem !important; }}
      [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{ background: rgba(255,255,255,.14); }}
      [data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"] {{
        background: {DEEP_BLUE}; border-color: {SOFT_ORANGE};
      }}
      h1, h2, h3, h4 {{ color: {DEEP_BLUE}; font-family: 'Nunito', sans-serif; letter-spacing: -.02em; }}
      .block-container {{ max-width: 1600px; padding-top: 1.35rem; padding-bottom: 2.8rem; }}
      .hero {{
        background: linear-gradient(112deg, {MIDNIGHT_NAVY} 0%, {DEEP_BLUE} 66%, {STEEL_BLUE} 100%);
        border-radius: 22px; padding: 30px 34px; margin: 4px 0 24px 0; color: {PURE_WHITE};
        animation: floatIn .55s ease both;
      }}
      .hero .eyebrow {{ color: {SOFT_ORANGE}; font-size: .82rem; font-weight: 900; letter-spacing: .15em; text-transform: uppercase; margin-bottom: 9px; }}
      .hero h1 {{ color: {PURE_WHITE}; font-size: 2.35rem; line-height: 1.18; margin: 0 0 10px 0; font-weight: 900; }}
      .hero p {{ color: {LIGHT_BLUE}; margin: 0; font-size: 1.12rem; line-height: 1.62; max-width: 1050px; }}
      .kpi-grid {{ display:grid; grid-template-columns: repeat(4,minmax(0,1fr)); gap: 14px; margin: 14px 0 24px 0; }}
      .kpi-card {{ background:{PURE_WHITE}; border:1px solid {SOFT_BORDER}; border-radius:22px; padding:20px 21px; min-height:128px; animation: floatIn .55s ease both; }}
      .kpi-card.accent {{ background:{VIBRANT_ORANGE}; border-color:{VIBRANT_ORANGE}; }}
      .kpi-label {{ color:{SLATE_GRAY}; font-size:.94rem; font-weight:800; margin-bottom:8px; }}
      .kpi-value {{ color:{MIDNIGHT_NAVY}; font-family:'IBM Plex Mono',monospace; font-size:1.9rem; font-weight:700; line-height:1.2; }}
      .kpi-help {{ color:{SLATE_GRAY}; font-size:.82rem; margin-top:8px; line-height:1.45; }}
      .kpi-card.accent .kpi-label,.kpi-card.accent .kpi-value,.kpi-card.accent .kpi-help {{ color:{MIDNIGHT_NAVY}; }}
      .segment-card {{ background:{PURE_WHITE}; border:1px solid {SOFT_BORDER}; border-radius:22px; padding:19px 20px; min-height:155px; animation: floatIn .55s ease both; }}
      .segment-top {{ display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:8px; }}
      .segment-id {{ color:{SLATE_GRAY}; font-size:.78rem; font-weight:900; letter-spacing:.08em; }}
      .segment-name {{ color:{MIDNIGHT_NAVY}; font-size:1.13rem; font-weight:900; margin-bottom:5px; }}
      .segment-count {{ color:{MIDNIGHT_NAVY}; font-family:'IBM Plex Mono',monospace; font-size:1.62rem; font-weight:700; }}
      .segment-share {{ color:{SLATE_GRAY}; font-size:.84rem; }}
      .segment-desc {{ color:{SLATE_GRAY}; font-size:.86rem; margin-top:9px; line-height:1.5; }}
      .note-box {{ background:{LIGHT_BLUE}; border:1px solid {SOFT_BORDER}; border-radius:18px; padding:14px 17px; color:{DEEP_BLUE}; font-size:.96rem; line-height:1.65; animation: floatIn .55s ease both; }}
      .metric-number {{ font-family:'IBM Plex Mono',monospace; }}
      .stMetric {{ background:{PURE_WHITE}; border:1px solid {SOFT_BORDER}; border-radius:22px; padding:16px 18px; animation: floatIn .55s ease both; }}
      [data-testid="stMetricLabel"] {{ color:{SLATE_GRAY} !important; font-size:.98rem !important; font-weight:800 !important; }}
      [data-testid="stMetricValue"] {{ color:{MIDNIGHT_NAVY} !important; font-family:'IBM Plex Mono',monospace; font-size:1.9rem !important; }}
      .stButton > button, .stDownloadButton > button {{ border-radius:9999px; border:1px solid {DEEP_BLUE}; background:{PURE_WHITE}; color:{DEEP_BLUE}; font-weight:800; padding:.55rem 1rem; }}
      .stButton > button:hover, .stDownloadButton > button:hover {{ border-color:{VIBRANT_ORANGE}; background:{LIGHT_BLUE}; color:{MIDNIGHT_NAVY}; }}
      [data-testid="stTabs"] button {{ border-radius:9999px 9999px 0 0; font-weight:800; font-size:.96rem; }}
      [data-testid="stTabs"] button[aria-selected="true"] {{ color:{DEEP_BLUE}; border-bottom-color:{VIBRANT_ORANGE}; }}
      [data-testid="stDataFrame"] {{ border:1px solid {SOFT_BORDER}; border-radius:16px; overflow:hidden; }}
      [data-testid="stExpander"] {{ border:1px solid {SOFT_BORDER}; border-radius:16px; background:{PURE_WHITE}; }}
      .small-muted {{ color:{SLATE_GRAY}; font-size:.91rem; line-height:1.58; }}
      .formula-card {{ background:{PURE_WHITE}; border:1px solid {SOFT_BORDER}; border-radius:20px; padding:17px 19px; min-height:165px; animation:floatIn .55s ease both; }}
      .formula-title {{ font-size:.86rem; font-weight:900; letter-spacing:.08em; color:{SLATE_GRAY}; text-transform:uppercase; }}
      .formula-value {{ font-size:1.13rem; font-weight:900; color:{DEEP_BLUE}; margin:9px 0 9px 0; line-height:1.4; }}
      .formula-example {{ font-size:.91rem; color:{SLATE_GRAY}; line-height:1.58; }}
      .preview-basket {{ background:linear-gradient(135deg, rgba(82,122,155,.08), rgba(242,140,40,.10)); border:1px dashed {STEEL_BLUE}; border-radius:22px; padding:21px 23px; animation:floatIn .55s ease both; }}
      .preview-row {{ display:flex; gap:10px; flex-wrap:wrap; margin:11px 0 0 0; }}
      .pill-tag {{ display:inline-block; background:{PURE_WHITE}; border:1px solid {SOFT_BORDER}; border-radius:9999px; padding:8px 12px; font-size:.90rem; font-weight:800; color:{MIDNIGHT_NAVY}; }}
      .icon-badge {{ display:inline-flex; align-items:center; justify-content:center; width:44px; height:44px; border-radius:9999px; background:{VIBRANT_ORANGE}; color:{MIDNIGHT_NAVY}; font-size:1.2rem; font-weight:900; }}
      @media (max-width: 850px) {{
        .kpi-grid {{ grid-template-columns: repeat(2,minmax(0,1fr)); }}
        .hero h1 {{ font-size:2rem; }}
        .hero p {{ font-size:1rem; }}
      }}
      @media (max-width: 520px) {{
        .kpi-grid {{ grid-template-columns:1fr; }}
        .hero {{ padding:21px; }}
        .hero h1 {{ font-size:1.75rem; }}
      }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================================
# 2. DATA LOADING & VALIDATION
# ============================================================================

@st.cache_data(show_spinner=False)
def load_csv(filename: str) -> pd.DataFrame | None:
    for folder in SEARCH_DIRS:
        path = folder / filename
        if path.exists():
            try:
                return pd.read_csv(path, low_memory=False)
            except pd.errors.EmptyDataError:
                return pd.DataFrame()
            except Exception as exc:
                st.warning(f"File {filename} tidak dapat dibaca: {exc}")
                return None
    return None

DATA_FILES = {
    "monthly": "monthly_summary.csv",
    "products": "product_summary.csv",
    "country": "country_summary.csv",
    "summary": "summary_info.csv",
    "invoice": "invoice_summary.csv.gz",
    "product_daily": "product_sales_daily.csv.gz",
    "rules": "association_rules.csv",
    "frequent": "frequent_itemsets.csv",
    "apriori_eval": "apriori_model_evaluation.csv",
    "rfm": "rfm_customer_segments.csv",
    "profiles": "cluster_profile.csv",
    "k_selection": "kmeans_model_selection.csv",
    "kmeans_eval": "kmeans_model_evaluation.csv",
    "stockcode_summary": "stockcode_summary.csv",
    "stockcode_audit": "stockcode_audit.csv",
    "missing_values": "missing_value_comparison.csv",
    "iqr": "iqr_summary.csv",
    "skewness": "rfm_skewness.csv",
    "preprocessing_audit": "preprocessing_audit.csv",
    "algorithm_comparison": "algorithm_comparison.csv",
    "apriori_sensitivity": "apriori_support_sensitivity.csv",
    "price_zero_sensitivity": "apriori_price_zero_sensitivity.csv",
    "pca_variance": "pca_explained_variance.csv",
}
DATA = {key: load_csv(filename) for key, filename in DATA_FILES.items()}

REQUIRED = ["monthly", "products", "country", "summary", "invoice", "product_daily", "rules", "rfm", "profiles", "k_selection"]
missing_files = [DATA_FILES[key] for key in REQUIRED if DATA.get(key) is None]
if missing_files:
    st.error("Dashboard belum dapat dimuat. File wajib tidak ditemukan: " + ", ".join(missing_files))
    st.info("Pastikan app.py dan file CSV/CSV.GZ berada dalam folder deployment yang sama, atau di subfolder data/ maupun output/.")
    st.stop()

monthly = DATA["monthly"].copy()
products = DATA["products"].copy()
country = DATA["country"].copy()
summary_info = DATA["summary"]
invoice = DATA["invoice"].copy()
product_daily = DATA["product_daily"].copy()
rules = DATA["rules"].copy()
rfm = DATA["rfm"].copy()
profiles = DATA["profiles"].copy()
k_selection = DATA["k_selection"].copy()

invoice["InvoiceDate"] = pd.to_datetime(invoice["InvoiceDate"], errors="coerce")
product_daily["Date"] = pd.to_datetime(product_daily["Date"], errors="coerce")
for col in ["Revenue", "Quantity", "Product_Count", "Customer_ID"]:
    if col in invoice.columns:
        invoice[col] = pd.to_numeric(invoice[col], errors="coerce")
for col in ["Revenue", "Quantity_Sold", "Invoice_Count"]:
    if col in product_daily.columns:
        product_daily[col] = pd.to_numeric(product_daily[col], errors="coerce")
for col in ["Customer ID", "Recency", "Frequency", "Monetary", "Cluster", "PC1", "PC2"]:
    if col in rfm.columns:
        rfm[col] = pd.to_numeric(rfm[col], errors="coerce")
for col in ["Cluster", "Customer_Count", "Recency_Median", "Frequency_Median", "Monetary_Median", "Recency_Mean", "Frequency_Mean", "Monetary_Mean", "Customer_Share_Percent"]:
    if col in profiles.columns:
        profiles[col] = pd.to_numeric(profiles[col], errors="coerce")
for col in ["support", "confidence", "lift"]:
    if col in rules.columns:
        rules[col] = pd.to_numeric(rules[col], errors="coerce")

# Normalize itemset text and prepare the rule lookup.
def split_itemset(value) -> list[str]:
    if pd.isna(value):
        return []
    raw = str(value).strip()
    if not raw:
        return []
    # Notebook export format: "StockCode - Description | StockCode - Description".
    return [part.strip() for part in raw.split("|") if part.strip()]

rules["_antecedent_items"] = rules["antecedents"].apply(split_itemset)
rules["_consequent_items"] = rules["consequents"].apply(split_itemset)

# Dataset metadata values are taken from the notebook export.
def summary_value(label: str, fallback=0):
    try:
        row = summary_info.loc[summary_info["Indikator"].astype(str).eq(label), "Nilai"]
        if len(row):
            value = row.iloc[0]
            try:
                return int(float(value))
            except Exception:
                return value
    except Exception:
        pass
    return fallback

clean_rows = summary_value("Jumlah baris produk untuk analisis", 1_005_883)
customer_count = summary_value("Jumlah pelanggan teridentifikasi", int(rfm["Customer ID"].nunique()))
rule_count = int(len(rules))

# ============================================================================
# 3. SHARED HELPERS
# ============================================================================

def money(value) -> str:
    try:
        return f"£{float(value):,.2f}"
    except Exception:
        return "£0.00"


def number(value) -> str:
    try:
        return f"{int(round(float(value))):,}"
    except Exception:
        return "0"


def pct(value, digits=1) -> str:
    try:
        return f"{float(value):.{digits}f}%"
    except Exception:
        return "0.0%"


def page_header(title: str, subtitle: str, eyebrow: str = "ONLINE RETAIL II · RETAIL INTELLIGENCE DASHBOARD"):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{escape(eyebrow)}</div><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def section_title(title: str, note: str | None = None):
    st.subheader(title)
    if note:
        st.markdown(f'<div class="small-muted">{escape(note)}</div>', unsafe_allow_html=True)


def kpi_cards(items):
    cards = []
    for i, (label, value, note) in enumerate(items):
        cls = "kpi-card accent" if i == 0 else "kpi-card"
        cards.append(
            f'<div class="{cls}"><div class="kpi-label">{escape(str(label))}</div>'
            f'<div class="kpi-value">{escape(str(value))}</div>'
            f'<div class="kpi-help">{escape(str(note))}</div></div>'
        )
    st.markdown('<div class="kpi-grid">' + "".join(cards) + '</div>', unsafe_allow_html=True)

def concept_cards(cards):
    html = []
    for title, formula, example in cards:
        html.append(
            f'<div class="formula-card">'
            f'<div class="formula-title">{escape(title)}</div>'
            f'<div class="formula-value">{escape(formula)}</div>'
            f'<div class="formula-example">{escape(example)}</div>'
            f'</div>'
        )
    st.markdown('<div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:13px;">' + ''.join(html) + '</div>', unsafe_allow_html=True)


def preview_basket_panel(rule_frame: pd.DataFrame):
    """Show one real Apriori rule as a visual basket-to-recommendation example."""
    if rule_frame.empty:
        st.info("Belum ada aturan Apriori yang dapat ditampilkan sebagai contoh.")
        return

    valid = rule_frame.dropna(subset=["support", "confidence", "lift"]).copy()
    if valid.empty:
        st.info("Kolom metrik aturan Apriori belum memiliki data yang cukup untuk pratinjau.")
        return

    sample = valid.sort_values(["confidence", "lift", "support"], ascending=False).iloc[0]
    antecedent = escape(str(sample["antecedents"]))
    consequent = escape(str(sample["consequents"]))
    support_value = pct(float(sample["support"]) * 100, 2)
    confidence_value = pct(float(sample["confidence"]) * 100, 1)
    lift_value = f"{float(sample['lift']):.2f}"

    st.markdown(
        f'<div class="preview-basket">'
        f'<div style="display:flex;align-items:center;gap:13px;flex-wrap:wrap;">'
        f'<span class="icon-badge">🛒</span><div>'
        f'<div style="font-size:1.15rem;font-weight:900;color:{MIDNIGHT_NAVY};">Contoh alur rekomendasi dari data Apriori</div>'
        f'<div class="small-muted">Contoh ini diambil dari salah satu aturan aktual pada dataset, bukan produk yang ditentukan secara manual.</div>'
        f'</div></div>'
        f'<div class="preview-row"><span class="pill-tag">Keranjang awal: {antecedent}</span></div>'
        f'<div style="font-size:1.5rem;margin:9px 0 3px 0;color:{VIBRANT_ORANGE};font-weight:900;">↓</div>'
        f'<div class="preview-row"><span class="pill-tag">Produk pelengkap yang disarankan: {consequent}</span></div>'
        f'<div class="preview-row">'
        f'<span class="pill-tag">Support: {support_value}</span>'
        f'<span class="pill-tag">Confidence: {confidence_value}</span>'
        f'<span class="pill-tag">Lift: {lift_value}</span>'
        f'</div>'
        f'<div style="margin-top:13px;font-size:.93rem;color:{SLATE_GRAY};line-height:1.6;">Alurnya: pelanggan memasukkan produk ke keranjang, sistem mencari aturan yang antecedent-nya cocok, lalu menampilkan consequent sebagai rekomendasi produk pelengkap.</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, height: int = 410):
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(family="Nunito, sans-serif", color=MIDNIGHT_NAVY, size=12),
        paper_bgcolor=PURE_WHITE,
        plot_bgcolor=PURE_WHITE,
        margin=dict(l=20, r=20, t=55, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        colorway=CHART_COLORS,
    )
    fig.update_xaxes(showgrid=False, linecolor=SOFT_BORDER, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=SOFT_BORDER, zeroline=False)
    return fig


def show_table(frame: pd.DataFrame, height: int = 330):
    st.dataframe(frame, use_container_width=True, hide_index=True, height=height)


def csv_download(frame: pd.DataFrame, filename: str, label: str = "Unduh CSV"):
    st.download_button(label, frame.to_csv(index=False).encode("utf-8-sig"), filename, "text/csv")


def format_profile_table(frame: pd.DataFrame, show_business_names: bool = True) -> pd.DataFrame:
    view = frame.copy()
    if show_business_names:
        view["Nama Segmen"] = view["Cluster"].map(CLUSTER_NAMES).fillna("Cluster " + view["Cluster"].astype(int).astype(str))
        view["Rekomendasi Aksi"] = view["Cluster"].map(CLUSTER_ACTIONS)
    else:
        view["Nama Segmen"] = "Cluster " + view["Cluster"].astype(int).astype(str)
        view["Rekomendasi Aksi"] = "Label teknis; interpretasikan berdasarkan profil RFM, bukan sebagai peringkat."
    ordered = [
        "Cluster", "Nama Segmen", "Customer_Count", "Customer_Share_Percent",
        "Recency_Median", "Frequency_Median", "Monetary_Median",
        "Recency_Mean", "Frequency_Mean", "Monetary_Mean", "Rekomendasi Aksi"
    ]
    view = view[[c for c in ordered if c in view.columns]].rename(columns={
        "Cluster":"ID", "Customer_Count":"Jumlah Pelanggan", "Customer_Share_Percent":"Porsi Pelanggan (%)",
        "Recency_Median":"Median Recency (hari)", "Frequency_Median":"Median Frequency (invoice)",
        "Monetary_Median":"Median Monetary (£)", "Recency_Mean":"Rata-rata Recency (hari)",
        "Frequency_Mean":"Rata-rata Frequency", "Monetary_Mean":"Rata-rata Monetary (£)"
    })
    return view


def make_cluster_cards(profile: pd.DataFrame):
    html_cards = []
    bg_map = {0: LIGHT_BLUE, 1: "#FFF2E4", 2: "#E8F1F7", 3: "#EEF2F8"}
    for _, row in profile.sort_values("Cluster").iterrows():
        cid = int(row["Cluster"])
        name = CLUSTER_NAMES.get(cid, f"Cluster {cid}")
        color = CLUSTER_COLORS.get(cid, STEEL_BLUE)
        html_cards.append(
            f'<div class="segment-card" style="background:{bg_map.get(cid, PURE_WHITE)};">'
            f'<div class="segment-top"><span class="segment-id">CLUSTER {cid}</span>'
            f'<span style="font-size:.72rem;font-weight:900;color:{color};">{escape(pct(row.get("Customer_Share_Percent",0)))}</span></div>'
            f'<div class="segment-name">{escape(name)}</div>'
            f'<div class="segment-count">{number(row.get("Customer_Count",0))}</div>'
            f'<div class="segment-share">pelanggan</div>'
            f'<div class="segment-desc">Median R: {number(row.get("Recency_Median",0))} hari · F: {number(row.get("Frequency_Median",0))} · M: {money(row.get("Monetary_Median",0))}</div>'
            f'</div>'
        )
    st.markdown('<div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:13px;">' + "".join(html_cards) + '</div>', unsafe_allow_html=True)


def filter_dates(frame: pd.DataFrame, date_col: str, month_range: tuple[str, str], countries: list[str] | None = None):
    out = frame.copy()
    if date_col in out.columns:
        dt = pd.to_datetime(out[date_col], errors="coerce")
        start = pd.Period(month_range[0], freq="M").start_time
        end = (pd.Period(month_range[1], freq="M") + 1).start_time
        out = out.loc[dt.ge(start) & dt.lt(end)].copy()
    if countries and "Country" in out.columns:
        out = out.loc[out["Country"].astype(str).isin(countries)].copy()
    return out


def get_item_options(frame: pd.DataFrame) -> list[str]:
    values = set()
    for col in ["antecedents", "consequents"]:
        if col in frame.columns:
            for itemset in frame[col].dropna().astype(str):
                values.update(split_itemset(itemset))
    return sorted(values)


@st.cache_data(show_spinner="Menghitung Hierarchical Clustering pada sampel pelanggan...")
def hierarchical_sample(rfm_frame: pd.DataFrame, k: int = 4, sample_cap: int = 3000) -> pd.DataFrame:
    cols = ["Customer ID", "Recency", "Frequency", "Monetary", "Country"]
    data = rfm_frame[cols].dropna(subset=["Recency", "Frequency", "Monetary"]).copy()
    sample = data.sample(n=min(sample_cap, len(data)), random_state=42).copy()
    x_log = np.log1p(sample[["Recency", "Frequency", "Monetary"]].clip(lower=0))
    x_scaled = StandardScaler().fit_transform(x_log)
    model = AgglomerativeClustering(n_clusters=k, linkage="ward", metric="euclidean")
    sample["Cluster_Pembanding"] = model.fit_predict(x_scaled)
    pca = PCA(n_components=2, random_state=42)
    coordinates = pca.fit_transform(x_scaled)
    sample["PC1_Pembanding"] = coordinates[:, 0]
    sample["PC2_Pembanding"] = coordinates[:, 1]
    sample["PCA_PC1_Variance"] = float(pca.explained_variance_ratio_[0])
    sample["PCA_PC2_Variance"] = float(pca.explained_variance_ratio_[1])
    return sample


def profile_from_labels(frame: pd.DataFrame, label_col: str) -> pd.DataFrame:
    result = frame.groupby(label_col).agg(
        Customer_Count=("Customer ID", "count"),
        Recency_Median=("Recency", "median"),
        Frequency_Median=("Frequency", "median"),
        Monetary_Median=("Monetary", "median"),
        Recency_Mean=("Recency", "mean"),
        Frequency_Mean=("Frequency", "mean"),
        Monetary_Mean=("Monetary", "mean"),
    ).reset_index().rename(columns={label_col: "Cluster"})
    result["Customer_Share_Percent"] = result["Customer_Count"] / len(frame) * 100
    return result

# ============================================================================
# 4. SIDEBAR & NAVIGATION
# ============================================================================

PAGES = [
    "01 · Data & Performance Explorer",
    "02 · Apriori Association Recommender",
    "03 · K-Means Clustering & Profile Analysis",
    "04 · Methodology & Algorithm Performance",
]

with st.sidebar:
    st.markdown(
        f'<div style="padding:8px 4px 15px 4px;">'
        f'<div style="font-size:1.85rem;font-weight:900;letter-spacing:.02em;line-height:1.12;color:{PURE_WHITE};">Online Retail II</div>'
        f'<div style="font-size:.82rem;font-weight:900;letter-spacing:.12em;color:{LIGHT_BLUE};text-transform:uppercase;">Retail Intelligence Dashboard</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div style="background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.13);border-radius:18px;padding:12px 13px;margin:2px 0 14px 0;">'
        f'<div style="font-size:.76rem;color:{SOFT_ORANGE};font-weight:900;letter-spacing:.1em;margin-bottom:8px;">DATASET OVERVIEW</div>'
        f'<div style="display:flex;justify-content:space-between;gap:8px;font-size:.92rem;margin:5px 0;"><span>Baris produk bersih</span><b>{number(clean_rows)}</b></div>'
        f'<div style="display:flex;justify-content:space-between;gap:8px;font-size:.92rem;margin:5px 0;"><span>Pelanggan teridentifikasi</span><b>{number(customer_count)}</b></div>'
        f'<div style="display:flex;justify-content:space-between;gap:8px;font-size:.92rem;margin:5px 0;"><span>Aturan asosiasi</span><b>{number(rule_count)}</b></div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    selected_page = st.radio("NAVIGASI", PAGES, label_visibility="collapsed")
    st.divider()
    st.caption("Online Retail II · 2009–2011")
    st.caption("Final Project Dashboard · Data Mining")

# ============================================================================
# 5. PAGE 1 — DATA & PERFORMANCE EXPLORER
# ============================================================================

if selected_page == PAGES[0]:
    page_header(
        "Data & Performance Explorer",
        "Bagian ini menjelaskan gambaran besar performa bisnis: tren penjualan, kontribusi negara, dan produk yang menonjol pada periode transaksi yang dipilih.",
    )

    month_options = sorted(invoice["InvoiceDate"].dropna().dt.to_period("M").astype(str).unique().tolist())
    if not month_options:
        month_options = sorted(monthly["YearMonth"].astype(str).unique().tolist())
    default_range = (month_options[0], month_options[-1]) if len(month_options) > 1 else month_options[0]

    with st.container(border=True):
        st.markdown("**Filter eksplorasi**")
        f1, f2, f3 = st.columns([1.35, 1.15, 1.0])
        keyword = f1.text_input("Pencarian item", placeholder="Ketik kode atau nama produk")
        country_options = sorted(invoice["Country"].dropna().astype(str).unique().tolist())
        selected_countries = f2.multiselect("Wilayah / negara", country_options, placeholder="Semua negara")
        top_n = f3.slider("Jumlah Top-N", min_value=5, max_value=20, value=10, step=1)
        f4, f5, f6 = st.columns([1, 2, 1.25])
        metric_choice = f4.selectbox("Urutan metrik utama", ["Revenue", "Quantity", "Transactions"], index=0)
        selected_months = f5.select_slider("Rentang waktu", options=month_options, value=default_range)
        category_col = "Category" if "Category" in product_daily.columns else ("Category" if "Category" in products.columns else None)
        if category_col:
            category_options = sorted((product_daily if category_col in product_daily.columns else products)[category_col].dropna().astype(str).unique().tolist())
            selected_categories = f6.multiselect("Kategori produk", category_options, placeholder="Semua kategori")
        else:
            selected_categories = []
            f6.multiselect("Kategori produk", [], disabled=True, help="Kategori produk tidak tersedia pada file ekspor saat ini.")
        if isinstance(selected_months, str):
            selected_months = (selected_months, selected_months)
        if not category_col:
            st.caption("Catatan data: dataset ekspor tidak memiliki taksonomi kategori produk. Filter wilayah/negara dan pencarian item tetap aktif; filter kategori akan tersedia jika kolom kategori ditambahkan pada ekspor.")

    invoice_view = filter_dates(invoice, "InvoiceDate", selected_months, selected_countries)
    product_view = filter_dates(product_daily, "Date", selected_months, selected_countries)
    if keyword.strip():
        mask = product_view["Description"].astype(str).str.contains(keyword.strip(), case=False, na=False) | product_view["StockCode"].astype(str).str.contains(keyword.strip(), case=False, na=False)
        product_view = product_view.loc[mask].copy()
    if selected_categories and category_col and category_col in product_view.columns:
        product_view = product_view.loc[product_view[category_col].astype(str).isin(selected_categories)].copy()

    revenue = float(invoice_view["Revenue"].sum()) if not invoice_view.empty else 0.0
    transactions = int(invoice_view["Invoice"].nunique()) if not invoice_view.empty else 0
    units = int(invoice_view["Quantity"].sum()) if not invoice_view.empty else 0
    customers = int(invoice_view["Customer_ID"].dropna().nunique()) if not invoice_view.empty else 0
    kpi_cards([
        ("Total Revenue", money(revenue), "Nilai pembelian produk · GBP"),
        ("Total Transaksi", number(transactions), "Invoice pada periode terpilih"),
        ("Unit Terjual", number(units), "Jumlah unit pada invoice valid"),
        ("Pelanggan Teridentifikasi", number(customers), "Customer ID unik pada periode terpilih"),
    ])

    section_title("Tren Penjualan Berkala", "Grafik area mengikuti metrik utama dan periode yang dipilih.")
    trend = invoice_view.copy()
    if not trend.empty:
        trend["Bulan"] = trend["InvoiceDate"].dt.to_period("M").astype(str)
        if metric_choice == "Revenue":
            trend_metric = trend.groupby("Bulan", as_index=False)["Revenue"].sum()
            y_col, y_label = "Revenue", "Revenue (£)"
        elif metric_choice == "Quantity":
            trend_metric = trend.groupby("Bulan", as_index=False)["Quantity"].sum()
            y_col, y_label = "Quantity", "Unit terjual"
        else:
            trend_metric = trend.groupby("Bulan", as_index=False)["Invoice"].nunique().rename(columns={"Invoice":"Transactions"})
            y_col, y_label = "Transactions", "Jumlah transaksi"
        fig = px.area(trend_metric, x="Bulan", y=y_col, markers=True, color_discrete_sequence=[VIBRANT_ORANGE])
        fig.update_traces(line=dict(color=VIBRANT_ORANGE, width=2.5), fillcolor="rgba(242,140,40,.22)")
        fig.update_layout(yaxis_title=y_label, xaxis_title="Bulan")
        st.plotly_chart(style_fig(fig, 360), use_container_width=True)
    else:
        st.info("Tidak ada transaksi pada kombinasi filter yang dipilih.")

    c1, c2 = st.columns([1, 1.2])
    with c1:
        section_title("Top 10 Negara", "Kontribusi wilayah berdasarkan metrik utama.")
        if not invoice_view.empty:
            if metric_choice == "Revenue":
                country_top = invoice_view.groupby("Country", as_index=False)["Revenue"].sum().sort_values("Revenue", ascending=False).head(10)
                x_metric = "Revenue"
            elif metric_choice == "Quantity":
                country_top = invoice_view.groupby("Country", as_index=False)["Quantity"].sum().sort_values("Quantity", ascending=False).head(10)
                x_metric = "Quantity"
            else:
                country_top = invoice_view.groupby("Country")["Invoice"].nunique().reset_index(name="Transactions").sort_values("Transactions", ascending=False).head(10)
                x_metric = "Transactions"
            fig_country = px.bar(country_top.sort_values(x_metric), x=x_metric, y="Country", orientation="h", color_discrete_sequence=[STEEL_BLUE])
            fig_country.update_layout(xaxis_title=x_metric, yaxis_title="Negara")
            st.plotly_chart(style_fig(fig_country, 410), use_container_width=True)
        else:
            st.info("Tidak ada data negara untuk filter ini.")

    with c2:
        section_title(f"Top {top_n} Produk", "Peringkat produk berdasarkan metrik yang dipilih.")
        if not product_view.empty:
            if metric_choice == "Revenue":
                product_top = product_view.groupby(["StockCode", "Description"], as_index=False)["Revenue"].sum().sort_values("Revenue", ascending=False).head(top_n)
                sort_col = "Revenue"
            elif metric_choice == "Quantity":
                product_top = product_view.groupby(["StockCode", "Description"], as_index=False)["Quantity_Sold"].sum().sort_values("Quantity_Sold", ascending=False).head(top_n)
                sort_col = "Quantity_Sold"
            else:
                product_top = product_view.groupby(["StockCode", "Description"], as_index=False)["Invoice_Count"].sum().sort_values("Invoice_Count", ascending=False).head(top_n)
                sort_col = "Invoice_Count"
            product_top["Item"] = product_top["StockCode"].astype(str) + " · " + product_top["Description"].astype(str)
            fig_products = px.bar(product_top.sort_values(sort_col), x=sort_col, y="Item", orientation="h", color_discrete_sequence=[DEEP_BLUE])
            fig_products.update_layout(xaxis_title=sort_col, yaxis_title="Produk")
            st.plotly_chart(style_fig(fig_products, 410), use_container_width=True)
            table = product_top.rename(columns={"StockCode":"Kode Produk", "Description":"Deskripsi", "Quantity_Sold":"Unit Terjual", "Invoice_Count":"Jumlah Invoice", "Revenue":"Revenue (£)"})
            show_table(table[[c for c in ["Kode Produk", "Deskripsi", "Unit Terjual", "Jumlah Invoice", "Revenue (£)"] if c in table.columns]], 300)
            csv_download(product_top, "top_products_filtered.csv", "Unduh tabel Top-N")
        else:
            st.info("Tidak ada produk yang cocok dengan pencarian dan filter yang dipilih.")

# ============================================================================
# 6. PAGE 2 — APRIORI ASSOCIATION RECOMMENDER
# ============================================================================

elif selected_page == PAGES[1]:
    page_header(
        "Apriori Association Recommender",
        "Bagian ini menjelaskan bagaimana Apriori menemukan produk yang sering dibeli bersama, lalu menerjemahkannya menjadi rekomendasi produk pelengkap melalui simulasi keranjang belanja.",
    )
    antecedent_options = sorted(rules["antecedents"].dropna().astype(str).unique().tolist())
    max_lift = float(rules["lift"].max()) if not rules.empty else 10.0
    max_lift = max(2.0, float(np.ceil(max_lift)))

    section_title("Memahami Support, Confidence, dan Lift", "Tiga metrik ini membantu pembaca memahami seberapa sering kombinasi produk muncul dan seberapa kuat hubungan antarproduk.")
    concept_cards([
        ("Support", "Seberapa sering kombinasi produk muncul", "Contoh: support 0,05 berarti 5% dari seluruh invoice memuat kombinasi item pada aturan."),
        ("Confidence", "Peluang item rekomendasi muncul setelah item utama dibeli", "Contoh: confidence 0,60 berarti dari 100 transaksi yang membeli item utama, sekitar 60 juga membeli item rekomendasi."),
        ("Lift", "Kekuatan hubungan dibanding kemunculan normal", "Contoh: lift 2,0 berarti item rekomendasi muncul dua kali lebih mungkin ketika item utama dibeli. Nilai di atas 1 menunjukkan asosiasi positif.")
    ])
    st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("**Filter aturan asosiasi**")
        st.caption("Gunakan filter ini setelah memahami arti support, confidence, dan lift agar pemilihan aturan lebih mudah dijelaskan saat presentasi.")
        a1, a2, a3 = st.columns([2, 1, 1])
        selected_antecedent = a1.selectbox("Item utama (Antecedent)", ["Semua item"] + antecedent_options, index=0)
        min_confidence = a2.slider("Minimum Confidence", 0.0, 1.0, 0.30, 0.01)
        min_lift = a3.slider("Minimum Lift", 1.0, max_lift, 1.0, 0.5)

    filtered_rules = rules.loc[(rules["confidence"] >= min_confidence) & (rules["lift"] >= min_lift)].copy()
    if selected_antecedent != "Semua item":
        selected_rules = filtered_rules.loc[filtered_rules["antecedents"].astype(str).eq(selected_antecedent)].copy()
    else:
        selected_rules = filtered_rules.copy()
    selected_rules = selected_rules.sort_values(["confidence", "lift", "support"], ascending=False)

    section_title("Tiga Rekomendasi Teratas", "Rekomendasi diurutkan berdasarkan confidence, kemudian lift dan support.")
    top_recs = selected_rules.head(3)
    if top_recs.empty:
        st.info("Tidak ada aturan yang memenuhi ambang filter. Turunkan minimum confidence atau minimum lift.")
    else:
        rec_cols = st.columns(3)
        for i, (_, row) in enumerate(top_recs.iterrows()):
            consequent = str(row["consequents"])
            antecedent = str(row["antecedents"])
            with rec_cols[i]:
                st.markdown(
                    f'<div class="segment-card" style="min-height:170px;">'
                    f'<div class="segment-id">REKOMENDASI {i+1}</div>'
                    f'<div style="font-weight:900;color:{MIDNIGHT_NAVY};font-size:1rem;margin:8px 0;">{escape(consequent)}</div>'
                    f'<div class="small-muted">Jika membeli: {escape(antecedent)}</div>'
                    f'<div style="display:flex;gap:12px;margin-top:13px;flex-wrap:wrap;">'
                    f'<span style="font-size:.92rem;color:{DEEP_BLUE};"><b>Confidence</b> {pct(row["confidence"]*100)}</span>'
                    f'<span style="font-size:.92rem;color:{STEEL_BLUE};"><b>Lift</b> {float(row["lift"]):.2f}</span>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )

    section_title("Daftar Aturan Asosiasi", "Tabel berisi aturan yang lolos filter confidence dan lift.")
    rules_display = selected_rules[["antecedents", "consequents", "support", "confidence", "lift"]].rename(columns={
        "antecedents":"Item utama (Antecedent)", "consequents":"Item rekomendasi (Consequent)",
        "support":"Support", "confidence":"Confidence", "lift":"Lift"
    })
    show_table(rules_display, 430)
    st.caption(f"Menampilkan seluruh {len(rules_display):,} aturan yang memenuhi filter. Tabel dapat digulir dan seluruh hasil dapat diunduh.")
    csv_download(rules_display, "association_rules_filtered.csv", "Unduh seluruh aturan terfilter")


    st.divider()
    section_title("Simulasi Keranjang Belanja", "Simulasi ini hanya menguji rekomendasi berdasarkan aturan Apriori; tidak membuat transaksi atau pesanan nyata.")
    item_options = get_item_options(rules)
    if "orii_basket" not in st.session_state:
        st.session_state["orii_basket"] = []
    if "orii_checkout" not in st.session_state:
        st.session_state["orii_checkout"] = False
    b1, b2, b3 = st.columns([2, 1, 1])
    chosen_item = b1.selectbox("Pilih item untuk keranjang", item_options, index=0 if item_options else None, placeholder="Pilih produk")
    if b2.button("+ Tambah", use_container_width=True, disabled=not bool(item_options)):
        if chosen_item and chosen_item not in st.session_state["orii_basket"]:
            st.session_state["orii_basket"].append(chosen_item)
            st.session_state["orii_checkout"] = False
        st.rerun()
    if b3.button("Kosongkan", use_container_width=True, disabled=not st.session_state["orii_basket"]):
        st.session_state["orii_basket"] = []
        st.session_state["orii_checkout"] = False
        st.rerun()

    basket_items = st.session_state["orii_basket"]
    if basket_items:
        st.markdown("**Item dalam keranjang**")
        for item in basket_items:
            st.markdown(f"- {escape(item)}")
        if st.button("Proses / Checkout", type="primary"):
            st.session_state["orii_checkout"] = True
            st.rerun()

        basket_set = set(basket_items)
        basket_rules = rules.loc[
            rules["_antecedent_items"].apply(lambda xs: bool(xs) and set(xs).issubset(basket_set))
            & (rules["confidence"] >= min_confidence)
            & (rules["lift"] >= min_lift)
        ].copy()
        if not basket_rules.empty:
            basket_rules["_new_consequents"] = basket_rules["_consequent_items"].apply(lambda xs: [x for x in xs if x not in basket_set])
            basket_rules = basket_rules.loc[basket_rules["_new_consequents"].map(bool)].copy()
            basket_rules = basket_rules.sort_values(["confidence", "lift", "support"], ascending=False)
            basket_rules["_recommendation_key"] = basket_rules["_new_consequents"].apply(lambda xs: " | ".join(xs))
            basket_rules = basket_rules.drop_duplicates(subset=["_recommendation_key"])
        if st.session_state["orii_checkout"]:
            st.success("Simulasi checkout selesai. Berikut item pelengkap yang direkomendasikan oleh aturan Apriori.")
        else:
            st.caption("Rekomendasi pelengkap akan diperbarui berdasarkan item yang ada di keranjang.")
        if basket_rules.empty:
            st.info("Belum ada aturan yang cocok dengan kombinasi item keranjang. Coba tambahkan item lain.")
        else:
            for _, row in basket_rules.head(5).iterrows():
                st.markdown(
                    f"- **{' + '.join(row['_new_consequents'])}** · Confidence {pct(row['confidence']*100)} · Lift {row['lift']:.2f}"
                )
    else:
        st.info("Keranjang masih kosong. Pilih produk, lalu tekan Tambah untuk memulai simulasi.")

# ============================================================================
# 7. PAGE 3 — K-MEANS CLUSTERING & PROFILE ANALYSIS
# ============================================================================

elif selected_page == PAGES[2]:
    page_header(
        "K-Means Clustering & Profile Analysis",
        "Bagian ini menjelaskan siapa kelompok pelanggan pada setiap cluster, apa perbedaan perilaku belanjanya, dan tindakan bisnis apa yang relevan untuk masing-masing segmen.",
    )
    make_cluster_cards(profiles)
    st.markdown(
        '<div class="note-box" style="margin:14px 0 18px 0;">ID Cluster 0–3 adalah label teknis K-Means, bukan peringkat pelanggan. Nama segmen merupakan interpretasi dari profil median RFM. Nama “Pelanggan Setia” adalah label perilaku pembelian berulang, bukan pengukuran loyalitas emosional. Nama “Pembeli Satu Kali” menggambarkan median Frequency = 1; tidak berarti setiap anggota cluster pasti hanya pernah bertransaksi satu kali.</div>',
        unsafe_allow_html=True,
    )

    v1, v2 = st.columns([1.25, 1])
    label_mode = v1.radio(
        "Pilihan tampilan label / algoritma klaster",
        ["Label Klaster K-Means", "ID Klaster Mentah", "Algoritma Pembanding"],
        horizontal=True,
    )
    if label_mode == "Algoritma Pembanding":
        st.caption("Hierarchical Clustering menggunakan Ward linkage pada sampel deterministik maksimal 3.000 pelanggan. Labelnya tidak disamakan dengan label K-Means.")
        hc_frame = hierarchical_sample(rfm, k=4, sample_cap=3000)
        cluster_col = "Cluster_Pembanding"
        x_col, y_col = "PC1_Pembanding", "PC2_Pembanding"
        chart_frame = hc_frame.copy()
        variance = [float(hc_frame["PCA_PC1_Variance"].iloc[0]), float(hc_frame["PCA_PC2_Variance"].iloc[0])]
        chart_frame["Label Tampilan"] = "Cluster " + chart_frame[cluster_col].astype(int).astype(str)
        profile_view = profile_from_labels(hc_frame, cluster_col)
        filter_options = sorted(chart_frame[cluster_col].dropna().astype(int).unique().tolist())
    else:
        cluster_col = "Cluster"
        x_col, y_col = "PC1", "PC2"
        chart_frame = rfm.dropna(subset=[x_col, y_col, cluster_col]).copy()
        variance_df = DATA.get("pca_variance")
        if variance_df is not None and len(variance_df) >= 2:
            variance = variance_df["Explained_Variance_Ratio"].astype(float).tolist()[:2]
        else:
            variance = [0.7621, 0.1888]
        if label_mode == "Label Klaster K-Means":
            chart_frame["Label Tampilan"] = chart_frame[cluster_col].astype(int).map(CLUSTER_NAMES)
        else:
            chart_frame["Label Tampilan"] = "Cluster " + chart_frame[cluster_col].astype(int).astype(str)
        profile_view = profiles.copy()
        filter_options = sorted(chart_frame[cluster_col].dropna().astype(int).unique().tolist())

    selected_clusters = v2.multiselect("Filter cluster", filter_options, default=filter_options)
    chart_frame = chart_frame.loc[chart_frame[cluster_col].astype(int).isin(selected_clusters)].copy()
    profile_view = profile_view.loc[profile_view["Cluster"].astype(int).isin(selected_clusters)].copy()

    section_title("Peta Pelanggan dalam Proyeksi PCA 2D", "PCA digunakan untuk visualisasi dua dimensi. K-Means tetap dilatih menggunakan fitur RFM yang telah ditransformasi log1p dan distandardisasi.")
    if len(chart_frame) > 4500:
        chart_frame = chart_frame.sample(4500, random_state=42)
    color_map = {}
    for cid in filter_options:
        if label_mode == "Label Klaster K-Means":
            color_map[CLUSTER_NAMES.get(cid, f"Cluster {cid}")] = CLUSTER_COLORS.get(cid, STEEL_BLUE)
        else:
            color_map[f"Cluster {cid}"] = CLUSTER_COLORS.get(cid, STEEL_BLUE)
    if not chart_frame.empty:
        fig_pca = px.scatter(
            chart_frame, x=x_col, y=y_col, color="Label Tampilan", color_discrete_map=color_map,
            hover_data={"Customer ID":True,"Recency":True,"Frequency":True,"Monetary":":.2f","Country":True},
            opacity=.72,
        )
        fig_pca.update_layout(
            xaxis_title=f"PC1 ({variance[0]*100:.1f}% varians)" if pd.notna(variance[0]) else "PC1",
            yaxis_title=f"PC2 ({variance[1]*100:.1f}% varians)" if pd.notna(variance[1]) else "PC2",
        )
        st.plotly_chart(style_fig(fig_pca, 490), use_container_width=True)
    else:
        st.info("Tidak ada pelanggan pada filter cluster yang dipilih.")

    section_title("Profil Setiap Cluster", "Median digunakan sebagai ringkasan utama karena distribusi RFM menceng. Nilai rata-rata juga ditampilkan untuk kelengkapan.")
    if label_mode == "Algoritma Pembanding":
        profile_display = profile_view.copy()
        profile_display["Nama Segmen"] = "Cluster Pembanding " + profile_display["Cluster"].astype(int).astype(str)
        profile_display["Rekomendasi Aksi"] = "Bandingkan karakteristik RFM cluster ini dengan hasil K-Means; jangan menyamakan ID antaralgoritma."
        profile_display = profile_display.rename(columns={
            "Cluster":"ID", "Customer_Count":"Jumlah Pelanggan", "Customer_Share_Percent":"Porsi Pelanggan (%)",
            "Recency_Median":"Median Recency (hari)", "Frequency_Median":"Median Frequency (invoice)",
            "Monetary_Median":"Median Monetary (£)", "Recency_Mean":"Rata-rata Recency (hari)",
            "Frequency_Mean":"Rata-rata Frequency", "Monetary_Mean":"Rata-rata Monetary (£)"
        })
    else:
        profile_display = format_profile_table(
            profile_view, show_business_names=(label_mode == "Label Klaster K-Means")
        )
    show_table(profile_display, 330)

    st.markdown("**Perbandingan median fitur RFM per cluster**")
    med_cols = st.columns(3)
    chart_specs = [
        ("Recency_Median", "Median Recency (hari)"),
        ("Frequency_Median", "Median Frequency (invoice)"),
        ("Monetary_Median", "Median Monetary (£)"),
    ]
    for col, (metric_col, title) in zip(med_cols, chart_specs):
        with col:
            if metric_col in profile_view.columns and not profile_view.empty:
                p = profile_view.copy()
                if label_mode == "Label Klaster K-Means":
                    p["Cluster Label"] = p["Cluster"].astype(int).map(CLUSTER_NAMES)
                else:
                    p["Cluster Label"] = "Cluster " + p["Cluster"].astype(int).astype(str)
                fig = px.bar(p, x="Cluster Label", y=metric_col, color="Cluster Label", color_discrete_map=color_map, title=title)
                fig.update_layout(showlegend=False, xaxis_title="", yaxis_title=title)
                st.plotly_chart(style_fig(fig, 300), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        section_title("Konsentrasi Pendapatan Pelanggan · Pareto 80/20", "Menunjukkan persentase kumulatif pendapatan yang disumbangkan oleh pelanggan dengan Monetary tertinggi.")
        pareto = rfm[["Customer ID", "Monetary"]].dropna().sort_values("Monetary", ascending=False).copy()
        total_money = pareto["Monetary"].sum()
        if total_money > 0:
            pareto["Porsi Pelanggan (%)"] = (np.arange(1, len(pareto)+1) / len(pareto)) * 100
            pareto["Pendapatan Kumulatif (%)"] = pareto["Monetary"].cumsum() / total_money * 100
            idx80 = int(np.argmax(pareto["Pendapatan Kumulatif (%)"].to_numpy() >= 80))
            customer_share_80 = float(pareto.iloc[idx80]["Porsi Pelanggan (%)"])
            fig_pareto = px.line(pareto, x="Porsi Pelanggan (%)", y="Pendapatan Kumulatif (%)", color_discrete_sequence=[VIBRANT_ORANGE])
            fig_pareto.add_hline(y=80, line_dash="dash", line_color=STEEL_BLUE)
            fig_pareto.add_vline(x=customer_share_80, line_dash="dash", line_color=DEEP_BLUE)
            fig_pareto.update_layout(annotations=[dict(x=customer_share_80, y=80, text=f"{customer_share_80:.1f}% pelanggan", showarrow=True, arrowhead=2)])
            st.plotly_chart(style_fig(fig_pareto, 360), use_container_width=True)
            st.caption(f"Sekitar {customer_share_80:.1f}% pelanggan menyumbang 80% pendapatan pelanggan teridentifikasi pada dataset RFM.")
    with c2:
        section_title("Korelasi Spearman Fitur RFM", "Korelasi peringkat menunjukkan arah dan kekuatan hubungan monotonik antarvariabel RFM.")
        corr = rfm[["Recency", "Frequency", "Monetary"]].corr(method="spearman")
        fig_corr = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale=[[0,"#EAF1F8"],[.5,"#FFFFFF"],[1,VIBRANT_ORANGE]], aspect="auto")
        fig_corr.update_layout(coloraxis_colorbar_title="Spearman")
        st.plotly_chart(style_fig(fig_corr, 360), use_container_width=True)

    st.divider()
    section_title("Penjelasan Anggota Segmen", "Pilih cluster untuk melihat Customer ID dan nilai RFM setiap pelanggan. Data ini menjawab siapa saja yang termasuk dalam masing-masing segmen.")
    if label_mode == "Algoritma Pembanding":
        member_frame = hc_frame.loc[hc_frame["Cluster_Pembanding"].astype(int).isin(selected_clusters)].copy()
        member_frame["Cluster"] = member_frame["Cluster_Pembanding"].astype(int)
        member_frame["Nama Segmen"] = "Cluster Pembanding " + member_frame["Cluster"].astype(int).astype(str)
    else:
        member_frame = rfm.loc[rfm["Cluster"].astype(int).isin(selected_clusters)].copy()
        if label_mode == "Label Klaster K-Means":
            member_frame["Nama Segmen"] = member_frame["Cluster"].astype(int).map(CLUSTER_NAMES)
        else:
            member_frame["Nama Segmen"] = "Cluster " + member_frame["Cluster"].astype(int).astype(str)
    m1, m2 = st.columns([1, 2])
    search_customer = m1.text_input("Cari Customer ID", placeholder="Contoh: 12347")
    max_rows = m2.slider("Jumlah baris yang ditampilkan", 25, 250, 100, 25)
    if search_customer.strip():
        member_frame = member_frame.loc[member_frame["Customer ID"].astype(str).str.contains(search_customer.strip(), na=False)]
    member_display = member_frame[[c for c in ["Customer ID", "Nama Segmen", "Cluster", "Country", "Recency", "Frequency", "Monetary"] if c in member_frame.columns]].copy()
    member_display = member_display.rename(columns={"Customer ID":"Customer ID", "Cluster":"ID Cluster", "Country":"Negara", "Recency":"Recency (hari)", "Frequency":"Frequency (invoice)", "Monetary":"Monetary (£)"})
    member_display = member_display.sort_values("Monetary (£)", ascending=False) if "Monetary (£)" in member_display.columns else member_display
    show_table(member_display.head(max_rows), 380)
    st.caption(f"Menampilkan {min(len(member_display), max_rows):,} dari {len(member_display):,} pelanggan yang cocok dengan filter. Unduh untuk melihat seluruh anggota yang cocok.")
    csv_download(member_display, "customer_cluster_members.csv", "Unduh anggota cluster")

# ============================================================================
# 8. PAGE 4 — METHODOLOGY & ALGORITHM PERFORMANCE
# ============================================================================

elif selected_page == PAGES[3]:
    page_header(
        "Methodology & Algorithm Performance",
        "Bagian ini menjelaskan kualitas data, jejak pembersihan, alur metodologi, serta evaluasi model agar hasil dashboard tetap lengkap tanpa menambah jumlah halaman.",
    )

    tab_quality, tab_hierarchical, tab_compare = st.tabs([
        "Kualitas Data & Pipeline",
        "Hierarchical Clustering",
        "Model Comparison & Insights",
    ])

    with tab_quality:
        section_title("Ringkasan Kualitas Data", "Tab ini merangkum kualitas data sebelum dan sesudah pembersihan, termasuk missing value, outlier, dan skewness.")
        with st.expander("1. Ringkasan Kualitas Data", expanded=True):
            st.markdown("**Perbandingan missing value sebelum dan sesudah penanganan**")
            missing_df = DATA.get("missing_values")
            if missing_df is not None:
                mv = missing_df.copy()
                first_col = mv.columns[0]
                mv = mv.rename(columns={first_col:"Variabel", "Sebelum":"Missing sebelum", "Sesudah":"Missing sesudah", "Berhasil_Diisi":"Jumlah terisi"})
                show_table(mv, 250)
            else:
                st.info("File missing_value_comparison.csv tidak tersedia.")

            st.markdown("**Ringkasan outlier dengan metode IQR**")
            iqr_df = DATA.get("iqr")
            if iqr_df is not None:
                iq = iqr_df.copy().rename(columns={iqr_df.columns[0]:"Variabel", "Q1":"Q1", "Q3":"Q3", "IQR":"IQR", "Batas_Bawah":"Batas bawah", "Batas_Atas":"Batas atas", "Jumlah_Outlier":"Jumlah outlier", "Persentase_Outlier":"Outlier (%)"})
                show_table(iq.round(3), 180)
                st.caption("Nilai ekstrem ditandai untuk audit dan tidak otomatis dihapus karena dapat merepresentasikan pembelian grosir atau transaksi khusus.")
            else:
                st.info("File iqr_summary.csv tidak tersedia.")

            st.markdown("**Perubahan skewness setelah transformasi log1p**")
            skew_df = DATA.get("skewness")
            if skew_df is not None:
                sk = skew_df.copy().rename(columns={skew_df.columns[0]:"Fitur RFM", "Sebelum log1p":"Sebelum log1p", "Sesudah log1p":"Sesudah log1p"})
                show_table(sk.round(4), 160)
            else:
                st.info("File rfm_skewness.csv tidak tersedia.")

        with st.expander("2. Audit Trail Pembersihan Data", expanded=False):
            audit_df = DATA.get("preprocessing_audit")
            if audit_df is not None:
                show_table(audit_df, 300)
                st.caption("Angka mengikuti audit preprocessing pada notebook Online Retail II. Missing Customer ID yang tidak dapat dipulihkan tetap dilaporkan dan tidak digunakan dalam segmentasi RFM.")
            else:
                st.warning("Audit trail belum tersedia.")

        with st.expander("3. Ringkasan Pipeline Analisis", expanded=False):
            p1, p2, p3 = st.columns(3)
            with p1:
                st.markdown("**Data Preparation**")
                st.markdown("1. Integrasi dua sheet\n2. Exact deduplication\n3. Pemeriksaan missing value\n4. Klasifikasi StockCode\n5. Pemisahan produk/nonproduk\n6. Validasi pembelian")
            with p2:
                st.markdown("**Customer Segmentation**")
                st.markdown("1. Agregasi RFM\n2. Transformasi log1p\n3. StandardScaler\n4. K-Means K=4\n5. PCA 2D untuk visualisasi\n6. Profil median cluster")
            with p3:
                st.markdown("**Market Basket Analysis**")
                st.markdown("1. Invoice produk valid\n2. Transaction encoding\n3. Frequent itemsets\n4. Apriori\n5. Association rules\n6. Support, Confidence, Lift")
            st.markdown('<div class="note-box">PCA hanya digunakan untuk memproyeksikan hasil ke dua dimensi. Model K-Means tetap menggunakan fitur RFM yang telah ditransformasi dan distandardisasi.</div>', unsafe_allow_html=True)

    with tab_hierarchical:
        section_title("Hierarchical Clustering sebagai Algoritma Pembanding", "Tab ini menampilkan hasil Agglomerative / Hierarchical Clustering dengan Ward linkage pada sampel deterministik, agar pembaca dapat melihat pembanding selain K-Means tanpa membuat halaman tambahan.")
        st.markdown('<div class="note-box">Hierarchical Clustering di sini digunakan sebagai <b>algoritma pembanding</b>. Label cluster pada tab ini tidak disamakan dengan label K-Means, sehingga interpretasinya harus dibaca terpisah.</div>', unsafe_allow_html=True)
        hc_frame = hierarchical_sample(rfm, k=4, sample_cap=3000)
        if hc_frame.empty:
            st.info("Data untuk Hierarchical Clustering tidak tersedia.")
        else:
            variance = [float(hc_frame["PCA_PC1_Variance"].iloc[0]), float(hc_frame["PCA_PC2_Variance"].iloc[0])]
            hc_frame["Label Tampilan"] = "Cluster " + hc_frame["Cluster_Pembanding"].astype(int).astype(str)
            fig_hc = px.scatter(
                hc_frame.sample(min(len(hc_frame), 2500), random_state=42),
                x="PC1_Pembanding",
                y="PC2_Pembanding",
                color="Label Tampilan",
                color_discrete_sequence=[MIDNIGHT_NAVY, STEEL_BLUE, VIBRANT_ORANGE, SOFT_ORANGE],
                hover_data={"Customer ID":True, "Recency":True, "Frequency":True, "Monetary":":.2f", "Country":True},
                opacity=.72,
            )
            fig_hc.update_layout(
                xaxis_title=f"PC1 ({variance[0]*100:.1f}% varians)",
                yaxis_title=f"PC2 ({variance[1]*100:.1f}% varians)",
                title="Proyeksi PCA 2D · Hierarchical Clustering",
            )
            st.plotly_chart(style_fig(fig_hc, 470), use_container_width=True)

            hc_profile = profile_from_labels(hc_frame, "Cluster_Pembanding")
            hc_profile["Nama Tampilan"] = "Cluster Pembanding " + hc_profile["Cluster"].astype(int).astype(str)
            hc_profile = hc_profile.rename(columns={
                "Cluster":"ID Cluster",
                "Customer_Count":"Jumlah Pelanggan",
                "Customer_Share_Percent":"Porsi Pelanggan (%)",
                "Recency_Median":"Median Recency (hari)",
                "Frequency_Median":"Median Frequency (invoice)",
                "Monetary_Median":"Median Monetary (£)",
                "Recency_Mean":"Rata-rata Recency (hari)",
                "Frequency_Mean":"Rata-rata Frequency (invoice)",
                "Monetary_Mean":"Rata-rata Monetary (£)",
            })
            section_title("Profil Cluster Hierarchical", "Median dan rata-rata ditampilkan agar pembaca dapat membandingkan bentuk segmen hasil Hierarchical dengan segmen utama K-Means.")
            show_table(hc_profile[[c for c in ["ID Cluster", "Nama Tampilan", "Jumlah Pelanggan", "Porsi Pelanggan (%)", "Median Recency (hari)", "Median Frequency (invoice)", "Median Monetary (£)", "Rata-rata Recency (hari)", "Rata-rata Frequency (invoice)", "Rata-rata Monetary (£)"] if c in hc_profile.columns]].round(2), 280)

            hc_members = hc_frame[[c for c in ["Customer ID", "Country", "Cluster_Pembanding", "Recency", "Frequency", "Monetary"] if c in hc_frame.columns]].copy()
            hc_members = hc_members.rename(columns={"Cluster_Pembanding":"ID Cluster", "Country":"Negara", "Recency":"Recency (hari)", "Frequency":"Frequency (invoice)", "Monetary":"Monetary (£)"})
            with st.expander("Lihat contoh anggota cluster pembanding", expanded=False):
                show_table(hc_members.sort_values("Monetary (£)", ascending=False).head(120), 320)
                csv_download(hc_members, "hierarchical_cluster_members.csv", "Unduh anggota cluster pembanding")

    with tab_compare:
        section_title("Evaluasi Jumlah Cluster (K)", "K dipilih dengan mempertimbangkan Elbow, Silhouette, Davies-Bouldin, Calinski-Harabasz, ukuran cluster, dan kegunaan segmentasi.")
        ks = k_selection.copy()
        for col in ["k", "inertia", "silhouette", "davies_bouldin", "calinski_harabasz"]:
            if col in ks.columns:
                ks[col] = pd.to_numeric(ks[col], errors="coerce")
        e1, e2 = st.columns(2)
        with e1:
            fig_elbow = px.line(ks, x="k", y="inertia", markers=True, color_discrete_sequence=[STEEL_BLUE])
            fig_elbow.add_vline(x=4, line_dash="dash", line_color=VIBRANT_ORANGE, annotation_text="K=4 dipilih")
            fig_elbow.update_layout(xaxis_title="Jumlah cluster (K)", yaxis_title="Inertia", title="Elbow Method")
            st.plotly_chart(style_fig(fig_elbow, 370), use_container_width=True)
        with e2:
            fig_dual = go.Figure()
            fig_dual.add_trace(go.Scatter(x=ks["k"], y=ks["silhouette"], mode="lines+markers", name="Silhouette Score", line=dict(color=DEEP_BLUE, width=3)))
            fig_dual.add_trace(go.Scatter(x=ks["k"], y=ks["davies_bouldin"], mode="lines+markers", name="Davies-Bouldin Index", yaxis="y2", line=dict(color=VIBRANT_ORANGE, width=3, dash="dot")))
            fig_dual.update_layout(title="Silhouette & Davies-Bouldin (Dual Axis)", xaxis_title="Jumlah cluster (K)", yaxis=dict(title="Silhouette Score"), yaxis2=dict(title="Davies-Bouldin Index", overlaying="y", side="right"))
            st.plotly_chart(style_fig(fig_dual, 370), use_container_width=True)
        show_table(ks.round(4), 260)
        st.markdown('<div class="note-box"><b>Keputusan metodologis:</b> K=2 memiliki metrik internal terbaik pada evaluasi yang tersimpan. K=4 tetap digunakan sebagai pilihan segmentasi utama secara provisional karena memberikan empat kelompok yang lebih terperinci untuk kebutuhan interpretasi bisnis. K=4 bukan optimum matematis mutlak.</div>', unsafe_allow_html=True)

        section_title("Perbandingan Algoritma Clustering", "Perbandingan K-Means dan Hierarchical Ward dilakukan pada sampel, fitur, dan nilai K yang sama sesuai notebook.")
        comp = DATA.get("algorithm_comparison")
        if comp is not None:
            comp_display = comp.copy().rename(columns={"K":"Jumlah Cluster", "Model":"Algoritma", "Silhouette":"Silhouette Score", "Davies_Bouldin":"Davies-Bouldin Index", "Calinski_Harabasz":"Calinski-Harabasz Score", "Smallest_Cluster_%":"Porsi Cluster Terkecil (%)"})
            show_table(comp_display.round(4), 230)
            st.markdown('<div class="note-box">Secara ringkas, <b>K-Means</b> dipilih sebagai model segmentasi utama karena lebih mudah diinterpretasikan dan lebih stabil untuk kebutuhan profil pelanggan. <b>Hierarchical Clustering</b> dipertahankan sebagai pembanding untuk memastikan pola segmentasi tidak hanya bergantung pada satu algoritma.</div>', unsafe_allow_html=True)
        else:
            st.info("File perbandingan algoritma tidak tersedia.")

        x1, x2 = st.columns(2)
        with x1:
            section_title("PCA Explained Variance", "Dua komponen utama mempertahankan sebagian besar variasi fitur RFM untuk visualisasi dua dimensi.")
            pca_df = DATA.get("pca_variance")
            if pca_df is not None:
                pca_show = pca_df.copy()
                pca_show["Explained Variance (%)"] = pca_show["Explained_Variance_Ratio"] * 100
                pca_show["Kumulatif (%)"] = pca_show["Cumulative_Explained_Variance"] * 100
                show_table(pca_show[["Komponen", "Explained Variance (%)", "Kumulatif (%)"]].round(2), 180)
            else:
                st.info("File pca_explained_variance.csv tidak tersedia.")
        with x2:
            section_title("Evaluasi Aturan Apriori", "Sensitivitas minimum support memengaruhi jumlah frequent itemsets yang terbentuk.")
            apr_sens = DATA.get("apriori_sensitivity")
            if apr_sens is not None:
                fig_sens = px.line(apr_sens, x="min_support", y="frequent_itemsets", markers=True, color_discrete_sequence=[VIBRANT_ORANGE])
                fig_sens.update_layout(xaxis_title="Minimum support", yaxis_title="Jumlah frequent itemsets", title="Sensitivitas Minimum Support")
                st.plotly_chart(style_fig(fig_sens, 350), use_container_width=True)
            else:
                st.info("File sensitivitas Apriori tidak tersedia.")

        scatter_rules = rules.dropna(subset=["support", "confidence", "lift"]).copy()
        fig_rules = px.scatter(
            scatter_rules, x="support", y="confidence", color="lift", color_continuous_scale=[LIGHT_BLUE, STEEL_BLUE, VIBRANT_ORANGE],
            hover_data={"antecedents":True,"consequents":True,"support":":.4f","confidence":":.3f","lift":":.2f"},
            title="Support vs Confidence · Warna menunjukkan Lift", opacity=.72,
        )
        fig_rules.update_layout(xaxis_title="Support", yaxis_title="Confidence", coloraxis_colorbar_title="Lift")
        st.plotly_chart(style_fig(fig_rules, 360), use_container_width=True)

        apr_eval = DATA.get("apriori_eval")
        if apr_eval is not None:
            st.markdown("**Ringkasan hasil Apriori**")
            show_table(apr_eval, 190)
        price_sens = DATA.get("price_zero_sensitivity")
        if price_sens is not None:
            with st.expander("Catatan sensitivitas Price = 0"):
                show_table(price_sens, 150)
                st.caption("Price = 0 dipertahankan pada analisis utama dan diberi penanda. Perbandingan sensitivitas disajikan sebagai pemeriksaan tambahan, bukan penggantian hasil utama.")

        st.markdown('<div style="height:42px"></div>', unsafe_allow_html=True)
        section_title("Pratinjau Visual Simulasi Keranjang", "Bagian ini diletakkan terpisah di bagian bawah sebagai pengingat visual bahwa Apriori pada dashboard tidak hanya bersifat konseptual, tetapi juga bisa digunakan untuk racikan rekomendasi produk pada simulasi keranjang belanja.")
        preview_basket_panel(rules)


# ============================================================================
# 9. FOOTER
# ============================================================================

st.markdown(
    f'<div style="border-top:1px solid {SOFT_BORDER};margin-top:32px;padding-top:12px;color:{SLATE_GRAY};font-size:.76rem;">'
    f'Online Retail II · Retail Intelligence Dashboard · Final Project Data Mining</div>',
    unsafe_allow_html=True,
)
