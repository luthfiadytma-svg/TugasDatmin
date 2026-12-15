"""Pembacaan sesuai kebutuhan dan agregasi. Tabel ekspor tetap utuh."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "invoice": (
        "invoice_summary.csv.gz",
        "Invoice,InvoiceDate,Customer_ID,Revenue,Quantity,Product_Count,Country",
    ),
    "daily": (
        "product_sales_daily.csv.gz",
        "Date,Country,StockCode,Quantity_Sold,Revenue,Invoice_Count,Description",
    ),
    "products": ("product_summary.csv", "StockCode,Description,Quantity_Sold,Revenue"),
    "monthly": ("monthly_summary.csv", "YearMonth,Invoice_Count,Units_Sold,Revenue"),
    "country": ("country_summary.csv", "Country,Invoice_Count,Revenue"),
    "summary": ("summary_info.csv", "Indikator,Nilai"),
    "rfm": (
        "rfm_customer_segments.csv",
        "Customer ID,Recency,Frequency,Monetary,Country,Cluster,PC1,PC2",
    ),
    "profiles": (
        "cluster_profile.csv",
        "Cluster,Customer_Count,Recency_Median,Frequency_Median,Monetary_Median,Customer_Share_Percent",
    ),
    "rules": ("association_rules.csv", "antecedents,consequents,support,confidence,lift"),
    "sets": ("frequent_itemsets.csv", "support,itemsets"),
    "ar_eval": ("apriori_model_evaluation.csv", "Metrik,Nilai"),
    "sensitivity": ("apriori_support_sensitivity.csv", "min_support,frequent_itemsets"),
    "zero": ("apriori_price_zero_sensitivity.csv", "Scenario,Frequent_Itemsets,Association_Rules"),
    "selection": (
        "kmeans_model_selection.csv",
        "k,inertia,silhouette,davies_bouldin,calinski_harabasz",
    ),
    "evaluation": ("kmeans_model_evaluation.csv", "Metrik,Nilai"),
    "compare": ("algorithm_comparison.csv", "K,Model,Silhouette,Davies_Bouldin,Calinski_Harabasz"),
    "pca": (
        "pca_explained_variance.csv",
        "Komponen,Explained_Variance_Ratio,Cumulative_Explained_Variance",
    ),
    "audit": ("preprocessing_audit.csv", "Tahap,Baris_Tersisa,Baris_Terbuang,Alasan"),
    "codes": ("stockcode_audit.csv", "StockCode,StockCode_Type,Row_Count"),
    "classes": ("stockcode_summary.csv", "StockCode_Type,Unique_StockCode,Row_Count"),
    "missing": ("missing_value_comparison.csv", "Sebelum,Sesudah,Berhasil_Diisi"),
    "iqr": ("iqr_summary.csv", "Q1,Q3,IQR,Jumlah_Outlier"),
    "skew": ("rfm_skewness.csv", "Sebelum log1p,Sesudah log1p"),
}
FEATURES = ["Recency", "Frequency", "Monetary"]
NUMERIC = {
    "Revenue",
    "Quantity",
    "Product_Count",
    "Quantity_Sold",
    "Invoice_Count",
    "Recency",
    "Frequency",
    "Monetary",
    "Cluster",
    "PC1",
    "PC2",
    "support",
    "confidence",
    "lift",
    "Customer_Count",
    "Recency_Median",
    "Frequency_Median",
    "Monetary_Median",
    "Customer_Share_Percent",
    "min_support",
    "frequent_itemsets",
    "Frequent_Itemsets",
    "Association_Rules",
    "k",
    "K",
    "inertia",
    "silhouette",
    "davies_bouldin",
    "calinski_harabasz",
    "Silhouette",
    "Davies_Bouldin",
    "Calinski_Harabasz",
    "Explained_Variance_Ratio",
    "Cumulative_Explained_Variance",
    "Baris_Tersisa",
    "Baris_Terbuang",
}


class DataIssue(ValueError):
    """Masalah pada satu tabel. Halaman lain tetap dapat dibuka."""


def revision(key):
    path = ROOT / FILES[key][0]
    try:
        s = path.stat()
    except OSError as exc:
        raise DataIssue(f"Berkas {path.name} tidak ditemukan di folder app.py.") from exc
    return (str(path), s.st_mtime_ns, s.st_size)


def read_export(key, path):
    """Normalisasi perbedaan header antara paket ZIP dan ekspor notebook."""
    filename, required = FILES[key]
    try:
        frame = pd.read_csv(
            path,
            dtype={"Invoice": "string", "StockCode": "string"},
            float_precision="round_trip",
            encoding="utf-8-sig",
        )
        rename = {
            "Unnamed: 0": "Variabel",
            "Min_Support": "min_support" if key == "sensitivity" else "Min_Support",
            "Skenario": "Scenario",
            "Sebelum_log1p": "Sebelum log1p",
            "Sesudah_log1p": "Sesudah log1p",
            "Ukuran_Cluster_Terkecil_Persen": "Smallest_Cluster_%",
        }
        if key == "sensitivity":
            rename["Frequent_Itemsets"] = "frequent_itemsets"
        frame.rename(columns=rename, inplace=True)
        if frame.empty:
            raise DataIssue(f"{filename} tidak memiliki baris data.")
        absent = set(required.split(",")) - set(frame)
        if absent:
            raise DataIssue(f"{filename} kehilangan kolom {', '.join(sorted(absent))}.")
        for col in NUMERIC.intersection(frame.columns):
            frame[col] = pd.to_numeric(frame[col], errors="raise")
            if not np.isfinite(frame[col]).all():
                raise DataIssue(f"{filename} memuat nilai kosong atau tidak valid di {col}.")
        for col in ("InvoiceDate", "Date"):
            if col in frame:
                frame[col] = pd.to_datetime(frame[col], errors="raise")
                if frame[col].isna().any():
                    raise DataIssue(f"{filename} memuat tanggal kosong.")
        for col in ("Customer ID", "Customer_ID"):
            if col in frame:
                frame[col] = pd.to_numeric(frame[col], errors="raise").astype("Int64").astype("string")
        if key in ("invoice", "rfm"):
            field = "Invoice" if key == "invoice" else "Customer ID"
            if frame[field].isna().any() or not frame[field].is_unique:
                raise DataIssue(f"{filename} harus memiliki satu baris per {field}.")
        if key == "rfm" and ((frame[FEATURES] < 0).any().any() or (frame.Frequency == 0).any()):
            raise DataIssue("RFM memuat nilai negatif atau Frequency nol. Periksa ekspor notebook.")
        if key == "rules" and (
            frame[["antecedents", "consequents"]].isna().any().any()
            or not (
                frame.support.between(0.005, 1)
                & frame.confidence.between(0.3, 1 + 1e-12)
                & (frame.lift > 1)
            ).all()
        ):
            raise DataIssue("Aturan tidak sesuai dengan ambang model Apriori tim. Periksa ekspor.")
        if key in ("daily", "invoice", "rfm") and frame.Country.isna().any():
            raise DataIssue(f"Label Country kosong dalam {filename}. Periksa ekspor.")
        if key in ("daily", "products"):
            if frame.StockCode.isna().any():
                raise DataIssue(f"{filename} memuat kode produk kosong.")
            frame["Description"] = frame.Description.fillna("Tanpa deskripsi")
        if key == "daily":
            for c in ["StockCode", "Country", "Description"]:
                frame[c] = frame[c].astype("category")
        if key in ("evaluation", "ar_eval"):
            labels = {
                "evaluation": {
                    "Jumlah cluster",
                    "Silhouette Score",
                    "Davies-Bouldin Index",
                    "Calinski-Harabasz Score",
                },
                "ar_eval": {
                    "Jumlah aturan asosiasi",
                    "Rata-rata support",
                    "Rata-rata confidence",
                    "Median lift",
                },
            }[key]
            frame["Nilai"] = pd.to_numeric(frame.Nilai, errors="raise")
            if (
                not labels.issubset(frame.Metrik)
                or not frame.Metrik.is_unique
                or not np.isfinite(frame.Nilai).all()
            ):
                raise DataIssue(f"Metrik dalam {filename} tidak lengkap atau tidak unik.")
        if key == "pca" and len(frame) < 2:
            raise DataIssue("Dua komponen PCA diperlukan untuk peta.")
        if key == "selection" and (4 not in frame.k.values or not frame.k.is_unique):
            raise DataIssue("Periksa kandidat K dan nilai K = 4 pada tabel evaluasi.")
        return frame
    except DataIssue:
        raise
    except (ValueError, TypeError, OSError, EOFError, OverflowError) as exc:
        raise DataIssue(
            f"Gagal membaca {filename}. Periksa format CSV, kompresi, dan tipe kolom."
        ) from exc


@st.cache_data(show_spinner=False, max_entries=32)
def _load(key, version):
    return read_export(key, version[0])


def load(key):
    return _load(key, revision(key))


def subset(df, dates, countries, field="InvoiceDate"):
    """Interval inklusif, termasuk semua jam pada tanggal akhir."""
    start, end = map(pd.Timestamp, dates)
    mask = (df[field] >= start) & (df[field] < end + pd.Timedelta(days=1))
    if countries:
        mask &= df.Country.isin(countries)
    return df.loc[mask]


def kpis(frame):
    n = frame.Invoice.nunique()
    total = float(frame.Revenue.sum())
    return {
        "Revenue": total,
        "Transactions": n,
        "Quantity": int(frame.Quantity.sum()),
        "Customers": frame.Customer_ID.nunique(dropna=True),
        "AOV": total / n if n else None,
    }


def growth(a, b):
    return None if a is None or b is None or b == 0 else (a - b) / abs(b) * 100


def previous_period(dates):
    a, b = dates
    return a - (b - a) - timedelta(days=1), a - timedelta(days=1)


def trends(df, dates, freq):
    """Periode tanpa invoice ditandai. Tidak mengisi celah dengan nilai buatan."""
    p = df.InvoiceDate.dt.to_period(freq)
    idx = pd.period_range(*dates, freq=freq)
    out = (
        df.groupby(p)
        .agg(
            Revenue=("Revenue", "sum"),
            Transactions=("Invoice", "nunique"),
            Quantity=("Quantity", "sum"),
        )
        .reindex(idx)
    )
    out["Parsial"] = (idx.start_time < pd.Timestamp(dates[0])) | (
        idx.end_time.normalize() > pd.Timestamp(dates[1])
    )
    out.index = idx.astype(str)
    return out.rename_axis("Periode").reset_index()


@st.cache_resource(show_spinner=False, max_entries=1)
def _daily_readonly(version):
    # Hanya dibaca melalui fungsi di bawah. Jangan mutasi tabel lintas sesi.
    return read_export("daily", version[0])


@st.cache_data(show_spinner=False, max_entries=14)
def product_totals(version, dates, countries):
    df = subset(_daily_readonly(version), dates, countries, "Date")
    out = (
        df.groupby("StockCode", observed=True)
        .agg(
            Description=("Description", "first"),
            Quantity_Sold=("Quantity_Sold", "sum"),
            Revenue=("Revenue", "sum"),
            Invoice_Count=("Invoice_Count", "sum"),
        )
        .reset_index()
    )
    return out.astype({"StockCode": "string", "Description": "string"})


@st.cache_data(show_spinner=False, max_entries=14)
def product_series(version, dates, countries, codes):
    full = _daily_readonly(version)
    df = subset(full.loc[full.StockCode.isin(codes)], dates, countries, "Date")
    monthly = df.groupby([df.Date.dt.strftime("%Y-%m"), "StockCode"], observed=True)[
        ["Revenue", "Quantity_Sold"]
    ].sum()
    return monthly.reset_index().astype({"StockCode": "string"})


def search_rows(df, cols, query):
    mask = pd.Series(False, index=df.index)
    for col in cols:
        mask |= df[col].astype("string").str.contains(query.strip(), case=False, regex=False, na=False)
    return df[mask]


def filter_rules(frame, support=0.005, confidence=0.3, lift=1.0, antecedent=None):
    keep = (frame.support >= support) & (frame.confidence >= confidence) & (frame.lift >= lift)
    if antecedent:
        keep &= frame.antecedents.eq(antecedent)
    return frame.loc[keep].sort_values(
        ["confidence", "lift", "support"], ascending=False, kind="stable"
    )


def items(value):
    return tuple(x.strip() for x in value.split("|") if x.strip())


def matches(rules, basket):
    """Input sudah diurutkan. Metrik selalu milik aturan lengkap A → B."""
    selected = set(basket)
    found = []
    used = set()
    for row in rules.itertuples(index=False):
        need = set(items(row.antecedents))
        if not need or not need.issubset(selected):
            continue
        extra = tuple(item for item in items(row.consequents) if item not in selected)
        key = frozenset(extra)
        if extra and key not in used:
            found.append({**row._asdict(), "Tambahan": " | ".join(extra)})
            used.add(key)
    return pd.DataFrame(found, columns=[*rules.columns, "Tambahan"])


def sensitivity(scenarios, rules):
    out = scenarios[["min_support", "frequent_itemsets"]].copy()
    groups = [rules.loc[rules.support >= v] for v in out.min_support]
    out["Association_Rules"] = [len(df) for df in groups]
    out["Mean_Confidence"] = [df.confidence.mean() for df in groups]
    out["Mean_Lift"] = [df.lift.mean() for df in groups]
    return out
