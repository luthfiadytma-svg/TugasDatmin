"""Lima layar terarah. Hanya dua layar pertama mengikuti filter penjualan."""

import plotly.graph_objects as go
import streamlit as st

from . import basket, home, kpi, sales
from . import data as d
from . import insights as ins
from . import ui as u

TITLES = (
    "Kinerja penjualan",
    "Produk dan wilayah teratas",
    "Produk yang dibeli bersama",
    "Kontribusi empat segmen",
    "Tindakan yang bisa diuji",
)


def turn(step):
    st.session_state["slide"] = max(0, min(len(TITLES) - 1, st.session_state["slide"] + step))


def toolbar(index):
    with st.container(key="slide_toolbar"):
        a, b, c, e = st.columns([3.1, 1.2, 1.3, 1.25], vertical_alignment="center")
        a.html(
            f'<div class="ori slide-track"><b>Online Retail II</b><span>{index + 1:02d} / {len(TITLES):02d}</span></div>'
        )
        b.button(
            "Kembali",
            icon=":material/chevron_left:",
            disabled=index == 0,
            key="prev_slide",
            on_click=turn,
            args=(-1,),
            width="stretch",
        )
        last = index == len(TITLES) - 1
        c.button(
            "Ulangi" if last else "Lanjut",
            icon=":material/replay:" if last else ":material/chevron_right:",
            key="next_slide",
            on_click=turn,
            args=(-index if last else 1,),
            type="primary",
            width="stretch",
        )
        e.button(
            "Keluar",
            icon=":material/close:",
            key="exit_slides",
            on_click=u.close_slides,
            width="stretch",
        )
        st.html(
            f'<div class="ori slide-progress"><span style="width:{100 * (index + 1) / len(TITLES)}%"></span></div>'
        )


def sales_views(index):
    invoices = d.load("invoice")
    limits = ins.bounds(invoices)
    dates, countries = st.session_state.get("slide_scope") or (limits, ())
    frame = d.subset(invoices, dates, countries)
    u.header(TITLES[index], "", f"{u.span(dates)} · {ins.region_name(countries)}", "Presentasi")
    if len(countries) > 1:
        st.caption("Wilayah terpilih · " + ", ".join(countries))
    if frame.empty:
        st.info(
            "Tidak ada transaksi pada filter ini. Klik Keluar untuk menyesuaikan filter di Penjualan."
        )
        return
    if index == 0:
        kpi.show(kpi.sales_cards(d.kpis(frame)), dates, countries, key="slide_counter")
        with u.panel("slide_trend"):
            peak = ins.top_month(frame, dates)
            if peak and peak[2] > 1:
                st.subheader(f"Puncak bulan penuh · {peak[0]} · {u.gbp(peak[1])}", anchor=False)
            else:
                st.subheader("Nilai pembelian selama periode terpilih", anchor=False)
            home.time_chart(frame, dates, big=True)
    else:
        u.note(ins.region_line(invoices, frame, dates, countries))
        col1, col2 = st.columns(2)
        with col1, u.panel("top_skus"):
            st.subheader("Produk menurut nilai pembelian", anchor=False)
            top = sales.products_at(dates, countries, limits).nlargest(5, "Revenue")
            u.ranks(top, "Revenue", "Description", u.gbp, "StockCode")
        with col2, u.panel("top_regions"):
            st.subheader("Wilayah menurut nilai pembelian", anchor=False)
            ranked = sales.markets(frame)
            u.ranks(ranked.head(5), "Revenue", "Country", u.gbp)
            if len(ranked) == 1:
                stats = d.kpis(frame)
                st.write(
                    f"{u.num(stats['Transactions'])} transaksi dengan rata-rata {u.gbp(stats['AOV'])} per struk."
                )


def rule_view():
    row = ins.best_rule()
    n = d.load("invoice").Invoice.nunique()
    u.header(
        TITLES[2],
        "Aturan dengan confidence tertinggi dalam hasil Apriori tim.",
        f"Seluruh histori · {u.num(n)} struk",
        "Presentasi",
    )
    with u.panel("slide_rule"):
        st.html(
            f'<div class="ori rec slide-rule"><div><div class="eyebrow">Jika struk berisi</div>'
            f'<strong>{basket.listing(row.antecedents)}</strong></div><div class="arr">→</div>'
            f'<div><div class="eyebrow">Sering muncul bersama</div><strong>{basket.listing(row.consequents)}</strong></div></div>'
        )
        st.html('<div class="ori">' + basket.meter(row.confidence) + "</div>")
        u.note(ins.evidence(row, n))
    u.cards(
        [
            ("Confidence", u.pct(row.confidence * 100, 2), "Dari struk berisi produk awal"),
            ("Support", u.pct(row.support * 100, 3), "Dari seluruh struk"),
            ("Lift", u.num(row.lift, 2) + "×", "Dibanding frekuensi dasar"),
        ]
    )
    st.caption(
        "Confidence tinggi berlaku pada struk yang berisi semua produk awal. Hubungan ini tidak membuktikan sebab-akibat."
    )


def segments():
    profile = ins.segment_summary()
    u.header(
        TITLES[3],
        "",
        f"Seluruh histori · {u.num(profile.Customer_Count.sum())} pelanggan ber-ID",
        "Presentasi",
    )
    u.note(ins.segment_text(profile))
    with u.panel("slide_share"):
        fig = go.Figure()
        for field, name, color in (
            ("Customer_Share_Percent", "Jumlah pelanggan", u.BLUE),
            ("ValueShare", "Nilai belanja", u.TEAL),
        ):
            fig.add_bar(
                y=[u.NAMES[c] for c in profile.index],
                x=profile[field],
                name=name,
                orientation="h",
                marker_color=color,
                texttemplate="%{x:.2f}%",
                textposition="outside",
                hovertemplate="%{y} · %{x:.2f}%<extra>" + name + "</extra>",
            )
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(ticksuffix="%", range=[0, 100])
        u.show(fig, 365)
        st.caption(
            f"Pangsa nilai belanja memakai {u.gbp(profile.Value.sum())} dari pelanggan teridentifikasi. Struk tanpa ID tidak masuk segmentasi."
        )


def actions():
    u.header(
        TITLES[4],
        "Saran untuk percobaan bisnis berdasarkan profil historis pelanggan.",
        "Seluruh histori · RFM dan K-Means",
        "Presentasi",
    )
    profile = ins.segment_summary()
    tiles = []
    for i, idea in ins.next_steps().items():
        tiles.append(
            f'<article><div class="eyebrow">Segmen {i} · {u.num(profile.at[i, "Customer_Count"])} pelanggan</div>'
            f"<b>{u.NAMES[i]}</b><div>{u.esc(idea)}</div></article>"
        )
    st.html('<div class="ori wrap"><div class="slide-actions">' + "".join(tiles) + "</div></div>")
    u.note(
        "Dua kelompok memperoleh skor internal terbaik. Tim sementara memakai empat kelompok untuk mengeksplorasi strategi yang berbeda. Dampak setiap strategi perlu diuji."
    )
    st.caption("Tim Online Retail II · " + " · ".join(ins.TEAM))


def render():
    index = st.session_state["slide"]
    st.html(
        '<style>[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="stExpandSidebarButton"]{display:none!important}'
        '[data-testid="stMainBlockContainer"]{max-width:1480px!important;padding-top:3.8rem!important}</style>'
    )
    toolbar(index)
    if index < 2:
        sales_views(index)
    elif index == 2:
        rule_view()
    elif index == 3:
        segments()
    else:
        actions()
