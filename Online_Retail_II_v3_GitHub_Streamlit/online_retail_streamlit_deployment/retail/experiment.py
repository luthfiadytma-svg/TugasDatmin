"""Laboratorium terpisah. Pelatihan dimulai hanya setelah pengguna meminta."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from threadpoolctl import threadpool_limits

from . import data as d
from . import models as m
from . import ui as u
from .clients import scatter
from .methods import evaluation_plot

KM = "K-Means"
HC = "Hierarchical"
BOTH = "Bandingkan keduanya"


def business(profile, sample):
    high = profile.loc[profile.Monetary_Median.idxmax()]
    frequent = profile.loc[profile.Frequency_Median.idxmax()]
    lapsed = profile.loc[profile.Recency_Median.idxmax()]
    st.subheader("Usulan berdasarkan median sampel")
    action = (
        "uji program loyalitas untuk mempertahankan pembelian"
        if high.Recency_Median <= sample.Recency.median()
        else "uji reaktivasi untuk pelanggan bernilai tinggi"
    )
    st.write(
        f"ID {int(high.Cluster)} memiliki median Monetary tertinggi ({u.gbp(high.Monetary_Median)}). Tim dapat {action}."
    )
    action = (
        "uji paket produk pelengkap untuk meningkatkan nilai keranjang"
        if frequent.Monetary_Median < sample.Monetary.median()
        else "pantau konsistensi pembelian ulang"
    )
    st.write(
        f"ID {int(frequent.Cluster)} memiliki median Frequency tertinggi ({u.num(frequent.Frequency_Median, 1)} invoice). Tim dapat {action}."
    )
    action = (
        "uji kampanye reaktivasi dan ukur respons aktual"
        if lapsed.Recency_Median > sample.Recency.median()
        and lapsed.Frequency_Median <= sample.Frequency.median()
        else "periksa penyebab jeda sebelum memberi insentif"
    )
    st.write(
        f"ID {int(lapsed.Cluster)} memiliki median Recency tertinggi ({u.num(lapsed.Recency_Median, 1)} hari). Tim dapat {action}."
    )


def tree(result):
    st.subheader("Dendrogram")
    fig = go.Figure()
    for xs, ys in zip(result["icoord"], result["dcoord"]):
        fig.add_scatter(
            x=xs,
            y=ys,
            mode="lines",
            line={"width": 1.6, "color": u.TEAL},
            showlegend=False,
            hovertemplate="Jarak %{y:.3f}<extra></extra>",
        )
    fig.update_yaxes(title="Jarak penggabungan")
    fig.update_xaxes(
        tickvals=np.arange(5, len(result["ivl"]) * 10, 10),
        ticktext=result["ivl"],
        tickangle=-75,
        tickfont_size=10,
    )
    u.show(fig, 320)
    st.caption(
        "Pohon diringkas menjadi 32 daun. Angka dalam kurung menunjukkan jumlah anggota cabang."
    )


def run_experiment(rfm, mode, features, k, linkage, metric):
    if mode == BOTH:
        work, scores, profiles = m.compare_models_cached(rfm, features, k, linkage, metric)
        u.table(scores, formats={c: "%.4f" for c in scores.columns if "Score" in c or "Index" in c})
        u.download(scores, "metrik_eksperimen")
        fig = go.Figure()
        for i, (name, frame) in enumerate(profiles.groupby("Model", sort=False)):
            y = frame.Customer_Count.sort_values(ascending=False)
            fig.add_bar(
                x=[f"Urutan {n + 1}" for n in range(len(y))], y=y, name=name, marker_color=u.COLORS[i]
            )
        fig.update_yaxes(title="Pelanggan")
        u.show(fig, 260)
        st.caption(
            "Ukuran kelompok diurutkan dari terbesar ke terkecil di setiap model. ID antarmodel tidak sejajar."
        )
        model = st.radio("Profil dan rekomendasi untuk", [KM, HC], horizontal=True)
        profile = profiles[profiles.Model == model]
        u.table(profile)
        business(profile, work)
        u.download(work, "label_perbandingan", "Unduh label kedua model")
        return

    if mode == KM:
        label = "Cluster_Model"
        work, scores, profile = m.fit_kmeans_cached(rfm, features, k)
    else:
        label = "Cluster_Hierarchical"
        work, scores, profile, branches = m.fit_hierarchical_cached(rfm, features, k, linkage, metric)
    u.cards(
        [
            ("Pelanggan", u.num(len(work)), f"{work[label].nunique()} cluster aktual"),
            ("Silhouette", u.num(scores["Silhouette Score"], 4), "Sampel berstrata"),
            ("Davies-Bouldin", u.num(scores["Davies-Bouldin Index"], 4), "Lebih rendah lebih baik"),
            (
                "Calinski-Harabasz",
                u.num(scores["Calinski-Harabasz Index"], 2),
                "Lebih tinggi lebih baik",
            ),
        ]
    )
    if mode == HC:
        tree(branches)
    else:
        st.caption(f"Inertia · {u.num(scores['Inertia'], 2)}")
        if st.toggle("Lihat evaluasi kandidat K = 2–8"):
            if features == tuple(d.FEATURES):
                st.caption("Tiga fitur asli · Tabel acuan notebook, Silhouette pada 5,000 pelanggan.")
                candidate = d.load("selection")
            else:
                st.caption(
                    "Konfigurasi khusus · Silhouette kandidat pada sampel berstrata hingga 2,500 pelanggan."
                )
                candidate = m.evaluate_kmeans_cached(rfm, features)
            evaluation_plot(candidate, "eksperimen")
    st.subheader("Peta dan profil eksperimen")
    scatter(work, label, features, key=f"ex_{mode}_{k}_{linkage}_{metric}_{'_'.join(features)}")
    u.table(profile)
    cluster = st.selectbox(
        "Anggota kelompok", sorted(work[label].unique()), format_func=lambda x: f"ID teknis {x}"
    )
    u.table(work.loc[work[label] == cluster, ["Customer ID", label, *d.FEATURES, "Country"]])
    u.download(work, "hasil_eksperimen", "Unduh semua label eksperimen")


def render():
    u.note(
        "Eksperimen terpisah dari hasil notebook. Label di sini hanya ID teknis. Nama segmen utama dan data sumber tetap sama."
    )
    with u.panel("controls"):
        mode = st.radio("Metode", [KM, HC, BOTH], horizontal=True, key="lab_model")
        a, b = st.columns([2, 1])
        features = tuple(
            a.multiselect("Fitur RFM", d.FEATURES, default=d.FEATURES, key="lab_features")
        )
        k = b.selectbox(
            "Jumlah cluster", list(range(2, 9)), index=2 if mode == KM else 0, key="lab_k_" + mode
        )
        linkage, metric = "ward", "euclidean"
        if mode != KM:
            l, r = st.columns(2)
            linkage = l.selectbox("Linkage", ["ward", "complete", "average"])
            metric = r.selectbox(
                "Jarak",
                ["euclidean"] if linkage == "ward" else ["euclidean", "cityblock", "cosine"],
                disabled=linkage == "ward",
                help="Ward hanya menggunakan jarak Euclidean.",
            )
            st.caption(
                "Sampel tetap 3,000 pelanggan (seed 42) dipilih sebelum standardisasi, sesuai eksperimen dashboard awal. Silhouette memakai sampel berstrata maksimal 2,000. Semua indeks evaluasi memakai jarak Euclidean di ruang fitur standar."
            )
        else:
            st.caption(
                "Seluruh pelanggan RFM · log1p dan StandardScaler · n_init = 20 · seed 42. Silhouette konfigurasi terpilih memakai sampel berstrata maksimal 3,000, sesuai eksperimen dashboard awal."
            )
        if len(features) < 2:
            st.warning("Pilih sedikitnya dua fitur RFM.")
            return
        current = (mode, features, k, linkage, metric, d.revision("rfm"))
        if st.button(
            "Jalankan eksperimen", type="primary", key="run_lab", icon=":material/play_arrow:"
        ):
            st.session_state["experiment"] = current
    if st.session_state.get("experiment") != current:
        st.caption("Jalankan konfigurasi ini untuk melihat hasilnya.")
        return
    # Hapus label dan koordinat tersimpan dari salinan kerja agar ekspor tidak ambigu.
    rfm = d.load("rfm")[["Customer ID", *d.FEATURES, "Country"]].copy()
    try:
        with st.spinner("Menghitung eksperimen dari data RFM…"), threadpool_limits(limits=1):
            run_experiment(rfm, mode, features, k, linkage, metric)
    except d.DataIssue:
        raise
    except (ValueError, FloatingPointError, MemoryError) as err:
        st.error(
            f"Konfigurasi belum dapat dihitung ({type(err).__name__}). Coba jarak Euclidean atau ubah fitur."
        )
