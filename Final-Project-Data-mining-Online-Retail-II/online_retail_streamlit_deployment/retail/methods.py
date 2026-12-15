"""Audit dan hasil notebook. Eksperimen hanya berjalan atas permintaan."""

import plotly.graph_objects as go
import streamlit as st

from . import data as d
from . import ui as u

EVAL_NAMES = {
    "silhouette": "Silhouette",
    "davies_bouldin": "Davies-Bouldin",
    "calinski_harabasz": "Calinski-Harabasz",
    "inertia": "Inertia",
}


def evaluation_plot(df, source="main"):
    metric = st.selectbox(
        "Metrik kandidat K", list(EVAL_NAMES), format_func=EVAL_NAMES.get, key="evaluate_" + source
    )
    fig = go.Figure(
        go.Scatter(
            x=df.k,
            y=df[metric],
            line_color=u.TEAL,
            mode="lines+markers",
            marker={"size": 9, "color": u.TEAL},
            hovertemplate="K = %{x}<br>%{y:.4f}<extra></extra>",
        )
    )
    if source == "main":
        fig.add_vline(x=4, line_dash="dot", line_color=u.BLUE)
        fig.add_scatter(
            x=[4],
            y=df.loc[df.k == 4, metric],
            mode="markers",
            marker={"size": 14, "color": u.BLUE, "symbol": "diamond"},
        )
        st.caption("Berlian biru menandai K = 4 yang digunakan untuk profil bisnis.")
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title="Jumlah kelompok (K)", dtick=1)
    fig.update_yaxes(title=EVAL_NAMES[metric])
    u.show(fig, 270)
    u.table(df, formats={k: "%.4f" for k in EVAL_NAMES})
    u.download(df, "evaluasi_" + source)


def saved():
    selection = d.load("selection")
    final = d.load("evaluation").set_index("Metrik").Nilai
    u.cards(
        [
            ("Model utama", f"K = {int(final['Jumlah cluster'])}", "Pilihan bisnis"),
            ("Silhouette", u.num(final["Silhouette Score"], 4), "Lebih tinggi lebih baik"),
            ("Davies-Bouldin", u.num(final["Davies-Bouldin Index"], 4), "Lebih rendah lebih baik"),
            (
                "Calinski-Harabasz",
                u.num(final["Calinski-Harabasz Score"], 2),
                "Lebih tinggi lebih baik",
            ),
        ],
        True,
    )
    with u.panel("kselection"):
        st.subheader("Mengapa tim menggunakan empat segmen?")
        u.note(
            "K = 2 memberi Silhouette dan Calinski-Harabasz tertinggi serta Davies-Bouldin terendah. "
            "Untuk eksplorasi bisnis, tim sementara memilih K = 4 agar dapat membedakan pelanggan berisiko, pembeli satu kali, pelanggan setia, dan pelanggan potensial."
        )
        st.caption(
            "Model dilatih dengan log1p dan StandardScaler pada RFM 5,853 pelanggan. Silhouette memakai sampel 5,000 pelanggan dengan seed 42. Dua indeks lainnya memakai semua pelanggan."
        )
        if u.guide_on():
            with st.expander("Cara membaca tiga ukuran kualitas kelompok"):
                st.markdown(
                    "**Silhouette** membandingkan kemiripan anggota dengan kelompok sendiri dan kelompok terdekat. Nilai lebih tinggi lebih baik.\n\n"
                    "**Davies-Bouldin** mengukur seberapa mirip kelompok yang satu dengan kelompok lain. Nilai lebih kecil lebih baik.\n\n"
                    "**Calinski-Harabasz** membandingkan keragaman antarkelompok dengan keragaman di dalam kelompok. Nilai lebih tinggi lebih baik."
                )
        evaluation_plot(selection)
    with u.panel("comparison"):
        st.subheader("K-Means dan Hierarchical Ward")
        st.caption(
            "Hasil notebook · Sampel yang sama berisi 3,000 pelanggan, seed 42, dengan standardisasi sebelum pengambilan sampel. Skor di sini khusus untuk perbandingan tersebut."
        )
        saved = d.load("compare")
        options = ["Silhouette", "Davies_Bouldin", "Calinski_Harabasz"]
        field = st.radio(
            "Indeks",
            options,
            format_func=lambda x: x.replace("_", "-"),
            horizontal=True,
            label_visibility="collapsed",
        )
        fig = go.Figure()
        for i, (name, group) in enumerate(saved.groupby("Model", sort=False)):
            fig.add_bar(
                x=[f"K = {k}" for k in group.K],
                y=group[field],
                name=name,
                marker_color=u.COLORS[i],
                text=[u.num(v, 4) for v in group[field]],
                textposition="outside",
                cliponaxis=False,
            )
        fig.update_yaxes(range=[0, saved[field].max() * 1.2])
        u.show(fig, 300)
        u.table(saved, formats={x: "%.4f" for x in options})
        u.download(saved, "perbandingan_notebook")
        st.caption(
            "Smallest_Cluster_% adalah persentase anggota cluster terkecil. Nomor cluster dari model yang berbeda tidak bisa disamakan."
        )
    with st.expander("Variasi yang dijelaskan oleh PCA"):
        u.table(d.load("pca"))
        st.caption("PC1 dan PC2 hanya dipakai untuk memproyeksikan hasil clustering.")


def apriori():
    metrics = d.load("ar_eval").set_index("Metrik").Nilai
    support = d.sensitivity(d.load("sensitivity"), d.load("rules"))
    zero = d.load("zero")
    u.cards(
        [
            ("Aturan", u.num(metrics["Jumlah aturan asosiasi"]), "Lift > 1"),
            ("Rerata support", u.pct(metrics["Rata-rata support"] * 100, 3), "Seluruh aturan"),
            ("Rerata confidence", u.pct(metrics["Rata-rata confidence"] * 100, 2), "Seluruh aturan"),
            ("Median lift", u.num(metrics["Median lift"], 2) + "×", "Per aturan"),
        ],
        True,
    )
    with u.panel("support"):
        st.subheader("Sensitivitas terhadap ambang support")
        st.caption(
            "Confidence ≥ 30%, lift > 1, panjang itemset maksimal tiga. Jumlah aturan dan kedua rerata dihitung dari ekspor aturan pada setiap ambang, sesuai prosedur notebook."
        )
        fig = go.Figure()
        for name, field, color, symbol in [
            ("Kombinasi produk", "frequent_itemsets", u.BLUE, "square"),
            ("Aturan", "Association_Rules", u.TEAL, "circle"),
        ]:
            fig.add_scatter(
                x=support.min_support * 100,
                y=support[field],
                name=name,
                mode="lines+markers",
                marker={"symbol": symbol, "size": 9},
                line_color=color,
                hovertemplate="Support ≥ %{x:.2f}%<br>%{y} " + name + "<extra></extra>",
            )
        fig.update_xaxes(tickvals=support.min_support * 100, ticksuffix="%")
        fig.update_yaxes(rangemode="tozero")
        u.show(fig, 290)
        u.table(
            support, formats={"min_support": "%.4f", "Mean_Confidence": "%.5f", "Mean_Lift": "%.4f"}
        )
        st.caption("Pada tabel, minimum support dan rerata confidence menggunakan proporsi 0–1.")
        u.download(support, "sensitivitas_support")
    with u.panel("price"):
        st.subheader("Sensitivitas terhadap harga nol")
        st.caption(
            "Kedua skenario memakai penyebut tetap 41,356 invoice. Terdapat 1,937 invoice dengan setidaknya satu produk berharga nol."
        )
        view = zero.copy()
        view["Scenario"] = view.Scenario.replace(
            {
                "Price=0 retained": "Harga nol dipertahankan",
                "Price=0 lines excluded; invoice denominator retained": "Baris harga nol dikeluarkan",
            }
        )
        u.table(
            view.rename(
                columns={
                    "Scenario": "Skenario",
                    "Frequent_Itemsets": "Kombinasi produk",
                    "Association_Rules": "Aturan",
                }
            )
        )
        u.note(
            "Analisis utama mempertahankan baris harga nol. Notebook mencatat 5,433 aturan yang sama, dua aturan hanya saat harga nol disertakan dan empat hanya saat dikeluarkan."
        )
        with st.expander("Statistik aturan utama"):
            u.table(metrics.reset_index())


def audit():
    steps = d.load("audit")
    raw, final = steps.Baris_Tersisa.iloc[[0, -1]]
    u.cards(
        [
            ("Baris mentah", u.num(raw), "Dua lembar data"),
            ("Baris dipisahkan", u.num(raw - final), "Seluruh tahap"),
            ("Produk terverifikasi", u.num(final), "Baris analisis"),
            ("Dipertahankan", u.pct(100 * final / raw, 2), "Dari data mentah"),
        ]
    )
    with u.panel("pipe"):
        st.subheader("Tahap pembersihan")
        st.caption(
            "Setelah duplikat identik dibuang, tim mengisi nilai kosong jika acuannya tunggal, memeriksa transaksi, lalu memisahkan kode nonproduk."
        )
        u.ranks(steps, "Baris_Tersisa", "Tahap", u.num, denominator=raw)
        u.table(steps)
        u.download(steps, "audit_preprocessing")
    section = st.selectbox(
        "Periksa lebih lanjut",
        ["Nilai hilang", "Outlier & transformasi", "Klasifikasi StockCode", "Ringkasan dataset"],
    )
    with u.panel("audit_detail"):
        if section == "Nilai hilang":
            st.subheader("Sebelum dan sesudah imputasi")
            data = d.load("missing")
            u.table(data, 375)
            st.caption(
                "Tahap ini memakai data setelah deduplikasi. Pada data produk akhir terdapat 229,226 baris tanpa Customer ID. Invoice tersebut tetap dapat masuk Apriori."
            )
        elif section == "Outlier & transformasi":
            st.subheader("Batas IQR")
            u.table(d.load("iqr"))
            st.caption(
                "Nilai ekstrem ditandai dan tetap dipertahankan. Transaksi dalam jumlah besar dapat mewakili pembelian grosir."
            )
            st.subheader("Kemencengan distribusi RFM")
            u.table(d.load("skew"))
            st.caption("Transformasi log1p diikuti StandardScaler sebelum clustering.")
        elif section == "Klasifikasi StockCode":
            st.subheader("Klasifikasi setelah deduplikasi")
            u.table(d.load("classes"), 355)
            data = d.load("codes")
            sub = st.multiselect(
                "Jenis kode",
                sorted(data.StockCode_Type.unique()),
                default=["Unclassified"] if "Unclassified" in data.StockCode_Type.values else [],
            )
            query = st.text_input("Kode atau contoh deskripsi", placeholder="Ketik kode produk")
            if sub:
                data = data[data.StockCode_Type.isin(sub)]
            if query:
                data = d.search_rows(
                    data, [k for k in ["StockCode", "Description_Example"] if k in data], query
                )
            if data.empty:
                st.info("Tidak ada kode yang cocok.")
            else:
                u.table(data, 360)
                u.download(data, "audit_stockcode")
        else:
            u.table(d.load("summary"), 630)
            st.caption(
                "Negara mencakup label seperti Unspecified dan European Community sebagaimana tercatat di data."
            )


def render():
    u.header(
        "Metode & evaluasi",
        "Hasil utama berasal dari notebook tim. Eksperimen memakai salinan data RFM dan tidak menimpa segmen utama.",
        "Seluruh histori",
        "Metodologi",
    )
    sub = u.navtabs(["Evaluasi cluster", "Evaluasi Apriori", "Kualitas data", "Eksperimen"], "lab")
    if u.guide_on():
        with st.expander("Mulai dari mana?", icon=":material/help_outline:"):
            st.markdown(
                "1. **Kualitas data** menunjukkan transaksi yang dipakai dan alasan beberapa baris dikeluarkan.\n"
                "2. **Evaluasi Apriori** menunjukkan perubahan jumlah pola ketika syaratnya diperketat.\n"
                "3. **Evaluasi cluster** membandingkan jumlah kelompok pelanggan. Tim menampilkan empat kelompok agar profil belanjanya mudah dibedakan. Dua kelompok mendapat skor internal terbaik.\n"
                "4. **Eksperimen** memungkinkan Anda mencoba pengaturan lain. Hasil utama tim tetap tersimpan."
            )
    if sub == "Evaluasi cluster":
        saved()
    elif sub == "Evaluasi Apriori":
        apriori()
    elif sub == "Kualitas data":
        audit()
    else:
        from .experiment import render as experiment

        experiment()
