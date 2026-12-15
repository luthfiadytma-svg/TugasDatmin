"""Kartu penjualan. Python menentukan target, browser hanya menggambar transisi."""

from pathlib import Path

import streamlit as st

from . import ui as u

ASSETS = Path(__file__).parent
_COMPONENT = None
if all((ASSETS / name).is_file() for name in ("kpi.css", "kpi.js")) and hasattr(st.components, "v2"):
    _COMPONENT = st.components.v2.component(
        "ori_sales_counter",
        html='<section class="counter-root" aria-label="Ringkasan penjualan"></section>',
        css=(ASSETS / "kpi.css").read_text(encoding="utf-8"),
        js=(ASSETS / "kpi.js").read_text(encoding="utf-8"),
    )


def metric(label, value, hint, *, money=False):
    """Kirim bilangan bulat dalam satuan sen GBP atau unit dan teks akhir yang persis."""
    if value is None:
        return {"label": label, "hint": hint, "money": money, "units": None, "text": "—"}
    formatted = format(value, ",.2f" if money else ",.0f")
    return {
        "label": label,
        "hint": hint,
        "money": money,
        "units": int(formatted.replace(",", "").replace(".", "")),
        "text": ("£" if money else "") + formatted,
    }


def sales_cards(stats):
    return [
        metric("Total Revenue", stats["Revenue"], "Nilai pembelian produk · GBP", money=True),
        metric("Transaksi", stats["Transactions"], "Struk unik"),
        metric("Unit terjual", stats["Quantity"], "Jumlah barang"),
        metric("Pelanggan", stats["Customers"], "ID pelanggan unik"),
        metric("Rata-rata transaksi", stats["AOV"], "Per struk · AOV", money=True),
    ]


def show(cards, dates, countries, *, key="sales_counter", query=""):
    # Kunci tetap antar-rerun. Scope terpisah dari target agar filter yang berbeda
    # dengan total yang kebetulan sama tetap dikenali sebagai pembaruan.
    if _COMPONENT is None:
        u.cards([(c["label"], c["text"], c["hint"]) for c in cards], accent=True)
        st.caption(
            "Angka tersedia tanpa animasi. Periksa retail/kpi.js, retail/kpi.css dan versi Streamlit di requirements.txt."
        )
        return
    data = {"cards": cards, "scope": [[x.isoformat() for x in dates], list(countries), query]}
    _COMPONENT(key=key, data=data, width="stretch", height="content", isolate_styles=True)
