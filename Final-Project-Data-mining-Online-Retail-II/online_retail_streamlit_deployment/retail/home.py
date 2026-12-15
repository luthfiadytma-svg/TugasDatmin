"""Beranda dan identitas proyek, selalu menggunakan seluruh histori."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import data as d
from . import insights as ins
from . import kpi, report
from . import ui as u


def time_chart(df, dates, *, big=False):
    """Gunakan bulan untuk riwayat panjang dan hari untuk pilihan pendek."""
    short = (dates[1] - dates[0]).days < 62
    series = d.trends(df, dates, "D" if short else "M")
    x = [ins.period(label, True) for label in series.Periode]
    values = [float(v) if pd.notna(v) else None for v in series.Revenue]
    colors = ["#F58E29" if part else u.TEAL for part in series.Parsial]
    labels = [
        f"{ins.period(row.Periode)}{' · sebagian' if row.Parsial else ''}<br>{u.gbp(row.Revenue)}"
        for row in series.itertuples()
    ]
    fig = go.Figure(
        go.Bar(
            x=x,
            y=values,
            marker_color=colors,
            marker_line_width=0,
            text=labels,
            textposition="none",
            hovertemplate="%{text}<extra></extra>",
        )
    )
    stride = max(1, (len(x) + 5) // 6)
    fig.update_layout(bargap=0.24, showlegend=False)
    fig.update_xaxes(
        type="category", tickmode="array", tickvals=x[::stride], tickangle=-27 if len(x) > 4 else 0
    )
    fig.update_yaxes(tickprefix="£", tickformat="~s", rangemode="tozero")
    u.show(fig, 343 if big else 235, key="slide_trend" if big else "home_trend")
    hints = []
    if series.Parsial.any():
        hints.append("Oranye menandai bulan yang hanya tercakup sebagian.")
    if series.Revenue.isna().any():
        hints.append("Celah dapat menandakan hari atau bulan tanpa transaksi.")
    if dates[1] == ins.bounds(d.load("invoice"))[1]:
        hints.append("Data berakhir pada 9 Desember 2011 pukul 12.50.")
    if hints:
        st.caption(" ".join(hints))


def highlights(df, dates):
    peak = ins.top_month(df, dates)
    profile = ins.segment_summary()
    loyal = profile.loc[2]
    rule = ins.best_rule()
    pair, total = ins.rule_counts(rule, df.Invoice.nunique())
    facts = [
        (
            "Penjualan",
            peak[0] if peak else "Periode terbatas",
            f"Nilai pembelian tertinggi di antara bulan penuh mencapai {u.gbp(peak[1])}."
            if peak
            else "Tidak ada bulan penuh pada rentang ini.",
            "Lihat penjualan",
            "sales",
            "Ringkasan",
            "trending_up",
        ),
        (
            "Keranjang",
            u.pct(rule.confidence * 100, 2),
            f"Pada aturan teratas, {u.num(pair)} dari {u.num(total)} struk berisi produk awal juga memuat produk pelengkap.",
            "Coba simulasi",
            "rules",
            "Simulasi",
            "shopping_bag",
        ),
        (
            "Pelanggan",
            u.pct(loyal.ValueShare, 2),
            f"Pangsa nilai belanja pelanggan setia. Segmen ini mencakup {u.pct(loyal.Customer_Share_Percent)} pelanggan ber-ID.",
            "Lihat segmen",
            "clients",
            "Profil segmen",
            "group",
        ),
    ]
    for i, (col, (label, number, line, action, page, sub, icon)) in enumerate(
        zip(st.columns(3), facts)
    ):
        with col, u.panel("story_" + page):
            font = "main-figure date" if i == 0 else "main-figure"
            st.html(
                f'<div class="ori story"><div class="eyebrow">{label}</div>'
                f'<div class="{font}">{u.esc(number)}</div><div class="story-caption">{u.esc(line)}</div></div>'
            )
            st.button(
                action,
                key=f"home_{page}",
                icon=f":material/{icon}:",
                on_click=u.jump,
                args=(page, sub),
                width="stretch",
            )


def render():
    df = d.load("invoice")
    dates = ins.bounds(df)
    u.header(
        "Ringkasan bisnis",
        "Telusuri penjualan, produk yang dibeli bersama, dan kebiasaan pelanggan dari data Online Retail II.",
        f"{u.span(dates)} · Semua wilayah",
        "Beranda",
    )
    kpi.show(kpi.sales_cards(d.kpis(df)), dates, (), key="home_counter")
    st.subheader("Tiga temuan utama", anchor=False)
    highlights(df, dates)
    chart, rank = st.columns([1.6, 1])
    with chart, u.panel("home_trend"):
        st.subheader("Nilai pembelian per bulan", anchor=False)
        time_chart(df, dates)
    with rank, u.panel("home_regions"):
        st.subheader("Lima wilayah teratas", anchor=False)
        ranked = df.groupby("Country").Revenue.sum().nlargest(5).reset_index()
        u.ranks(ranked, "Revenue", "Country", u.gbp)
        if df.Revenue.sum():
            st.caption(
                f"{ranked.iloc[0].Country} menyumbang {u.pct(ins.share(ranked.iloc[0].Revenue, df.Revenue.sum()), 2)} dari nilai pembelian."
            )
    if u.guide_on():
        u.steps(
            [
                ("Pilih periode", "Buka Penjualan untuk mengatur tanggal dan wilayah."),
                ("Coba keranjang", "Klik Isi contoh untuk melihat saran produk dari struk terdahulu."),
                (
                    "Kenali pelanggan",
                    "Buka Segmentasi pelanggan dan bandingkan pola belanja tiap kelompok.",
                ),
            ]
        )
    source, button = st.columns([3, 1], vertical_alignment="center")
    source.caption(
        "Sumber · Online Retail II, hasil pengolahan notebook tim. Beranda mencakup seluruh data. Untuk PDF dengan pilihan tanggal dan wilayah, buka Penjualan."
    )
    with button:
        report.download(dates, ())


def about():
    df = d.load("invoice")
    u.header(
        "Tentang proyek",
        "Proyek akhir mata kuliah Data Mining & Visualization.",
        "Online Retail II · V4",
        "Tentang proyek",
    )
    with u.panel("team"):
        st.subheader("Tim penyusun", anchor=False)
        st.html(
            '<div class="ori wrap"><div class="team-list">'
            + "".join(
                f"<div><b>{''.join(token[0] for token in name.split())}</b><span>{u.esc(name)}</span></div>"
                for name in ins.TEAM
            )
            + "</div></div>"
        )
    a, b = st.columns(2)
    with a, u.panel("project"):
        st.subheader("Pertanyaan penelitian", anchor=False)
        st.markdown(
            "1. Kapan dan di wilayah mana nilai pembelian tertinggi?\n"
            "2. Produk apa yang muncul bersama dalam satu struk?\n"
            "3. Bagaimana kebiasaan belanja tiap kelompok pelanggan berbeda?"
        )
        st.button("Buka ringkasan bisnis", on_click=u.jump, args=("home",), icon=":material/home:")
    with b, u.panel("project_data"):
        st.subheader("Data yang digunakan", anchor=False)
        st.write(
            f"Tim mengolah Online Retail II dari berkas online_retail_II.xlsx. Hasilnya mencakup {u.num(df.Invoice.nunique())} struk produk, {u.num(df.Country.nunique())} wilayah, dan {u.num(len(d.load('products')))} kode produk."
        )
        st.caption(
            f"{u.span(ins.bounds(df))} · Mata uang pound sterling (GBP). Data Desember 2011 berhenti pada 9 Desember pukul 12.50."
        )
    with u.panel("project_limits"):
        st.subheader("Cara membaca hasil", anchor=False)
        st.markdown(
            "**Penjualan** mengikuti tanggal dan wilayah terpilih. Total Revenue adalah jumlah nilai produk yang dibeli. Pembatalan, retur dan biaya dikeluarkan.\n\n"
            "**Apriori** memeriksa kemunculan bersama dalam seluruh struk produk. Pola tersebut tidak membuktikan sebab-akibat atau menjamin pembelian berikutnya.\n\n"
            "**Segmentasi** menggunakan jarak pembelian terakhir, frekuensi transaksi dan nilai belanja pelanggan ber-ID. Tim memilih empat segmen untuk eksplorasi bisnis. Dua segmen mendapat skor internal terbaik."
        )
        st.button(
            "Periksa metode dan evaluasi",
            on_click=u.jump,
            args=("lab", "Evaluasi cluster"),
            icon=":material/science:",
        )
