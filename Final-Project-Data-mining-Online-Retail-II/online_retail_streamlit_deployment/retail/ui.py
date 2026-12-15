"""Komponen bersama. HTML hanya untuk presentasi, interaksi tetap native."""

from __future__ import annotations

from base64 import b64encode
from functools import lru_cache
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

INK = "#132F46"
MUTED = "#50667A"
TEAL = "#08756D"
BLUE = "#285BA7"
AMBER = "#A25208"
VIOLET = "#7047A1"
COLORS = [TEAL, BLUE, VIOLET, AMBER, "#A33661", "#477721", "#775339", "#51617E"]
SEG_COLORS = {0: "#527A9B", 1: "#F7B267", 2: "#172B4D", 3: "#F28C28"}
NAMES = {
    0: "Pelanggan Berisiko",
    1: "Pembeli Satu Kali",
    2: "Pelanggan Setia",
    3: "Pelanggan Potensial",
}
MONTHS = ["", "Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
STYLE = Path(__file__).with_name("style.css")
FONT_DIR = STYLE.parent / "fonts"
CHART_FONT = "Nunito, Arial, sans-serif"


@lru_cache(maxsize=1)
def font_faces():
    """Satu sumber font lokal untuk aplikasi, grafik SVG, dan komponen KPI."""
    rules = []
    for family, weight, filename in (
        ("Nunito", "200 1000", "Nunito.woff2"),
        ("IBM Plex Mono", "700", "IBMPlexMono-Bold.woff2"),
    ):
        path = FONT_DIR / filename
        if path.is_file():
            encoded = b64encode(path.read_bytes()).decode("ascii")
            rules.append(
                f'@font-face{{font-family:"{family}";font-weight:{weight};font-style:normal;'
                f'font-display:swap;src:url("data:font/woff2;base64,{encoded}") format("woff2");}}'
            )
    return "\n".join(rules)


def esc(value):
    return escape(str(value))


def num(value, d=0):
    if value is None or pd.isna(value):
        return "—"
    return f"{value:,.{d}f}"


def gbp(value, d=2):
    return "—" if value is None or pd.isna(value) else "£" + num(value, d)


def pct(value, d=1):
    """Nilai input sudah dalam persen."""
    return "—" if value is None or pd.isna(value) else num(value, d) + "%"


def date_id(dt):
    return f"{dt.day} {MONTHS[dt.month]} {dt.year}"


def span(dates):
    return " – ".join(date_id(t) for t in dates)


def header(title, desc, scope, section):
    st.html(
        f'<div class="ori head"><div><div class="eyebrow">Online Retail II &nbsp; / &nbsp; {esc(section)}</div>'
        f'<h1>{esc(title)}</h1></div><div class="scope">{esc(scope)}</div></div>'
        + (f'<div class="ori"><div class="sub">{esc(desc)}</div></div>' if desc else "")
    )


def note(text, warning=False):
    st.html(f'<div class="ori note {"warning" if warning else ""}">{esc(text)}</div>')


def cards(values, accent=False):
    css = {4: "quad", 5: "five"}.get(len(values), "")
    tiles = []
    for i, (label, value, hint) in enumerate(values):
        tile = "primary" if i == 0 and accent else ("wide" if len(value) > 10 else "")
        tiles.append(
            f'<div class="tile {tile}"><small>{esc(label)}</small><strong>{esc(value)}</strong>'
            f"<span>{esc(hint)}</span></div>"
        )
    st.html(f'<div class="ori kpi"><div class="strip {css}">{"".join(tiles)}</div></div>')


def ranks(df, field, label, fmt, code=None, denominator=None):
    """Sumbu dimulai nol. Nama panjang tetap terlihat dan dapat membungkus."""
    upper = denominator if denominator is not None else df[field].max()
    lines = []
    for _, row in df.iterrows():
        size = 100 * row[field] / upper if upper else 0.0
        prefix = f"<em>{esc(row[code])}</em>" if code else ""
        lines.append(
            f'<div class="rankrow"><div class="rankhead"><span>{prefix}{esc(row[label])}</span>'
            f'<b>{esc(fmt(row[field]))}</b></div><div class="track" aria-hidden="true">'
            f'<div class="fill" style="width:{max(0, min(100, size)):.4f}%"></div></div></div>'
        )
    st.html('<div class="ori ranks">' + "".join(lines) + "</div>")


def panel(key):
    return st.container(key="panel_" + key, border=True)


def show(fig, height=330, *, key=None, select=False):
    big = "slide" in st.session_state
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin={"l": 12, "r": 20, "t": 16, "b": 14},
        colorway=COLORS,
        font={"family": CHART_FONT, "size": 16 if big else 13, "color": INK},
        separators=".,",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        hoverlabel={
            "bgcolor": INK,
            "font_color": "white",
            "font_size": 13,
            "font_family": CHART_FONT,
        },
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "x": 0,
            "title_text": "",
            "font_size": 15 if big else 12,
        },
    )
    fig.update_xaxes(automargin=True, showgrid=False, zeroline=False, tickfont_color=MUTED)
    fig.update_yaxes(
        automargin=True, gridcolor="#E2EAF0", zeroline=False, tickfont_color=MUTED, nticks=6
    )
    return st.plotly_chart(
        fig,
        key=key,
        theme=None,
        width="stretch",
        on_select="rerun" if select else "ignore",
        config={
            "displaylogo": False,
            "displayModeBar": False if big else "hover",
            "scrollZoom": False,
            "modeBarButtonsToRemove": ["autoScale2d", "zoomIn2d", "zoomOut2d"],
            "toImageButtonOptions": {"format": "png", "scale": 2, "filename": "Online-Retail-II"},
        },
    )


def table(df, height=315, formats=None):
    config = {
        k: st.column_config.NumberColumn(format=pattern) for k, pattern in (formats or {}).items()
    }
    st.dataframe(
        df,
        width="stretch",
        height=min(height, 39 + 35 * len(df)),
        hide_index=True,
        column_config=config,
    )


def download(df, filename, label="Unduh CSV"):
    st.download_button(
        label,
        df.to_csv(index=False).encode("utf-8-sig"),
        filename + ".csv",
        mime="text/csv",
        key="dl_" + filename,
        icon=":material/download:",
        on_click="ignore",
    )


NAV_SCRIPT = STYLE.with_name("navigation.js")


@lru_cache(maxsize=1)
def position_component():
    if not NAV_SCRIPT.is_file() or not hasattr(st.components, "v2"):
        return None
    return st.components.v2.component(
        "ori_page_position",
        js=NAV_SCRIPT.read_text(encoding="utf-8"),
        html="<span aria-hidden='true'></span>",
    )


def navtabs(options, key):
    # Satu cabang aktif. Kontrol tersembunyi tidak menjalankan perhitungan.
    with st.container(key="sections"):
        return st.radio(
            "Tampilan", options, horizontal=True, key="sections_" + key, label_visibility="collapsed"
        )


def position():
    # Hanya saat berpindah bagian. Jangan melompat saat mengganti filter / menambah barang.
    state = st.session_state
    page = state.get("page", "home")
    route = ("slides", state["slide"]) if "slide" in state else (page, state.get("sections_" + page))
    if state.get("_route") != route:
        state["_route"] = route
        state["_position"] = state.get("_position", 0) + 1
    scroll = position_component()
    if scroll is not None:
        with st.container(key="position_anchor"):
            scroll(
                key="route_position", data={"position": state["_position"]}, height=1, width="stretch"
            )


def start_slides():
    state = st.session_state
    page = state.get("page", "home")
    state["back_section"] = state.get("sections_" + page)
    state["slide"] = 0
    state["slide_scope"] = state.get("scope") if page == "sales" else None
    if page == "sales" and state.get("back_section") == "Bandingkan periode":
        a = state.get("compare_A")
        if a and len(a) == 2:
            state["slide_scope"] = (tuple(a), state["scope"][1])


def close_slides():
    state = st.session_state
    state.pop("slide", None)
    state.pop("slide_scope", None)
    jump(state["page"], state.pop("back_section", None))


def jump(page, sub=None):
    st.session_state["page"] = page
    if sub:
        st.session_state["sections_" + page] = sub


def guide_on():
    return st.session_state.get("show_guide", True) and "slide" not in st.session_state


def steps(items, active=None):
    if not guide_on():
        return
    cells = []
    for i, (title, body) in enumerate(items, start=1):
        current = ' aria-current="step"' if i == active else ""
        cells.append(
            f'<li{current}><span>{i}</span><div><b>{esc(title)}</b><div class="small">{esc(body)}</div></div></li>'
        )
    st.html('<div class="ori wrap"><ol class="steps">' + "".join(cells) + "</ol></div>")


def navigation():
    if STYLE.is_file():
        st.html("<style>" + font_faces() + STYLE.read_text(encoding="utf-8") + "</style>")
    else:
        st.warning("Pulihkan retail/style.css dari ZIP untuk menampilkan tata letak lengkap.")
    pages = {
        "home": ("Beranda", "home"),
        "sales": ("Penjualan", "monitoring"),
        "rules": ("Keranjang & Apriori", "shopping_bag"),
        "clients": ("Segmentasi pelanggan", "group"),
        "lab": ("Metode & evaluasi", "science"),
        "about": ("Tentang proyek", "info"),
    }
    current = st.session_state.setdefault("page", "home")
    with st.sidebar:
        st.html(
            '<div class="ori brand"><div class="logo" aria-hidden="true"><i></i><i></i><i></i></div>'
            '<div><b>Online Retail II</b><div class="small">Analitik ritel · V4</div></div></div>'
            '<div class="ori eyebrow">Ruang analisis</div>'
        )
        for key, (label, icon) in pages.items():
            st.button(
                label,
                key="nav_" + key,
                icon=f":material/{icon}:",
                width="stretch",
                type="primary" if current == key else "secondary",
                on_click=jump,
                args=(key,),
            )
        st.divider()
        st.button(
            "Mode presentasi",
            key="present",
            disabled=current == "sales"
            and st.session_state.get("sections_sales") == "Bandingkan periode"
            and "compare_A" in st.session_state
            and len(st.session_state.get("compare_A") or ()) != 2,
            icon=":material/slideshow:",
            width="stretch",
            on_click=start_slides,
            help="Buka lima layar presentasi. Mulai dari Penjualan untuk memakai filter periode dan wilayah aktif.",
        )
        st.toggle(
            "Panduan pemula",
            value=True,
            key="show_guide",
            help="Tampilkan petunjuk, contoh, dan langkah penggunaan di halaman yang dibuka.",
        )
    return "slides" if "slide" in st.session_state else current


def footer():
    with st.sidebar:
        if st.session_state.get("page") != "rules":
            st.button(
                "Simulasi keranjang",
                key="shortcut",
                icon=":material/shopping_cart:",
                width="stretch",
                on_click=jump,
                args=("rules", "Simulasi"),
            )
        st.divider()
        st.caption("Proyek akhir · Data Mining & Visualization")
        st.caption("1 Des 2009 – 9 Des 2011")
    with st.expander("Definisi metrik dan cakupan"):
        st.markdown(
            "**Total Revenue (nilai pembelian)** adalah jumlah Quantity × Price pada produk terverifikasi. Pembatalan, retur, "
            "biaya, dan kode nonproduk dikeluarkan. Harga nol tetap disertakan. Angka ini tidak mengukur laba atau penjualan bersih setelah retur.\n\n"
            "**Transaksi** menghitung invoice unik. **Unit** menjumlahkan Quantity. **Pelanggan** menghitung ID unik yang tersedia. "
            "**AOV** membagi nilai pembelian dengan jumlah invoice, termasuk invoice tanpa ID pelanggan.\n\n"
            "**Apriori** mencakup semua invoice produk. **RFM** hanya mencakup pelanggan ber-ID. "
            "Negara pada RFM adalah label yang paling sering muncul dan hanya digunakan sebagai atribut deskriptif.\n\n"
            "Sumber data dan model utama berasal dari ekspor notebook Online Retail II tim. Nilai pada kartu dibulatkan untuk dibaca. "
            "CSV mempertahankan presisi sumber, dengan titik sebagai pemisah desimal."
        )
