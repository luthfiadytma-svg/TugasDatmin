"""Laporan ringkas dua halaman, dibuat di memori. Dependensi PDF dimuat saat diperlukan."""

from io import BytesIO
from threading import RLock

import pandas as pd
import streamlit as st

from . import data as d
from . import insights as ins
from . import ui as u

INK, TEAL, GRAY, ORANGE = "#132F46", "#08756D", "#455F74", "#F58E29"
PALE, LINE, WHITE = "#E9F6F3", "#D8E4ED", "#FFFFFF"
SANS, BOLD, MONO = "ORNunito", "ORNunitoBold", "ORPlex"
_LOCK = RLock()


class Sheet:
    """Koordinat dari pojok kiri atas halaman A4. Semua angka dalam poin."""

    def __init__(self, output):
        from reportlab.lib.colors import HexColor
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFError, TTFont
        from reportlab.pdfgen.canvas import Canvas

        for name, path in (
            (SANS, "Nunito_400Regular.ttf"),
            (BOLD, "Nunito_700Bold.ttf"),
            (MONO, "IBMPlexMono-Bold.ttf"),
        ):
            if name not in pdfmetrics.getRegisteredFontNames():
                try:
                    pdfmetrics.registerFont(TTFont(name, str(u.FONT_DIR / path)))
                except TTFError as exc:
                    raise d.DataIssue("Font PDF tidak dapat digunakan.") from exc
        self.c = Canvas(output, pagesize=A4, pageCompression=1)
        self.c.setTitle("Online Retail II | Ringkasan bisnis")
        self.c.setAuthor("Tim Online Retail II")
        self.w, self.h = A4
        self.color = HexColor

    def box(self, x, y, w, h, color, r=0):
        self.c.setFillColor(self.color(color))
        self.c.roundRect(x, self.h - y - h, w, h, r, fill=1, stroke=0)

    def text(self, x, y, s, size=10, font=SANS, color=INK, align="left", limit=None):
        c = self.c
        s = str(s)
        if limit:
            size = min(size, size * limit / max(1, c.stringWidth(s, font, size)))
        c.setFont(font, size)
        c.setFillColor(self.color(color))
        draw = {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}
        draw[align](x, self.h - y, s)

    def wrap(self, x, y, s, width, size=10, leading=14, color=GRAY, font=SANS):
        from reportlab.lib.utils import simpleSplit

        for line in simpleSplit(s, font, size, width):
            self.text(x, y, line, size, font, color)
            y += leading
        return y

    def header(self, title, scope, page):
        self.box(0, 0, self.w, 6, TEAL)
        self.box(36, 28, 24, 24, INK, 6)
        for i, b in enumerate([7, 15, 11]):
            self.box(41 + i * 5.3, 47 - b, 3.6, b, WHITE if i == 1 else "#65D5C3", 1)
        self.text(69, 44, "ONLINE RETAIL II", 11, BOLD)
        self.text(559, 44, "ANALITIK RITEL     /     0" + str(page), 9, MONO, TEAL, "right")
        self.text(36, 87, title, 25, BOLD)
        self.text(36, 108, scope, 10, BOLD, TEAL, limit=522)
        self.box(36, 795, 523, 1, LINE)
        self.text(
            36,
            816,
            "Online Retail II   ·   Data Mining & Visualization   ·   Hasil pengolahan tim",
            8.5,
            SANS,
            GRAY,
        )
        self.text(559, 816, f"{page} / 2", 9, MONO, TEAL, "right")

    def stat(self, x, y, w, label, value, hint, featured=False):
        self.box(x, y, w, 84, ORANGE if featured else "#EFF4F8", 12)
        self.text(x + 13, y + 20, label, 10, BOLD)
        self.text(x + 13, y + 49, value, 19 if featured else 16, MONO, limit=w - 24)
        self.text(x + 13, y + 69, hint, 8.5, SANS, INK if featured else GRAY, limit=w - 24)


def _timeline(sheet, df, dates):
    short = (dates[1] - dates[0]).days < 62
    bars = d.trends(df, dates, "D" if short else "M")
    sheet.text(36, 284, "Nilai pembelian per " + ("hari" if short else "bulan"), 14, BOLD)
    maxv = max(1.0, float(bars.Revenue.max()))
    left, top, wide, height = 96, 308, 460, 96
    for frac in [0, 0.5, 1]:
        y = top + height * (1 - frac)
        sheet.box(left, y, wide, 0.55, LINE)
        sheet.text(
            left - 7, y + 3, u.gbp(maxv * frac, 2 if maxv < 50 else 0), 8, MONO, GRAY, "right", 54
        )
    step = wide / len(bars)
    stride = max(1, (len(bars) + 4) // 5)
    for i, row in enumerate(bars.itertuples()):
        x = left + step * (i + 0.5)
        if pd.notna(row.Revenue):
            size = height * row.Revenue / maxv
            bw = min(38, step * 0.72)
            if size > 0:
                sheet.box(x - bw / 2, top + height - size, bw, size, ORANGE if row.Parsial else TEAL)
            else:
                sheet.box(x - bw / 2, top + height - 1, bw, 1, TEAL)
        if i % stride == 0:
            sheet.text(x, 420, ins.period(row.Periode, True), 8, SANS, GRAY, "center")
    note = (
        "Oranye menunjukkan bulan yang hanya tercakup sebagian."
        if bars.Parsial.any()
        else "Hanya transaksi dalam rentang terpilih yang dihitung."
    )
    if bars.Revenue.isna().any():
        note += " Celah dapat terjadi saat tidak ada struk."
    sheet.text(36, 442, note, 9, SANS, GRAY, limit=521)


def _sales(sheet, dates, countries, invoices):
    df = d.subset(invoices, dates, countries)
    if df.empty:
        raise d.DataIssue("Tidak ada transaksi untuk laporan ini.")
    stats = d.kpis(df)
    sheet.header(
        "Kinerja penjualan", u.span(dates) + "   /   " + ins.region_name(countries) + "   /   GBP", 1
    )
    sheet.stat(
        36, 127, 216, "Total Revenue", u.gbp(stats["Revenue"]), "Nilai pembelian produk · GBP", True
    )
    sheet.stat(262, 127, 138, "Transaksi", u.num(stats["Transactions"]), "Jumlah struk unik")
    sheet.stat(410, 127, 149, "Rata-rata transaksi", u.gbp(stats["AOV"]), "Per struk")
    sheet.text(36, 237, "Unit terjual", 10, SANS, GRAY)
    sheet.text(107, 237, u.num(stats["Quantity"]), 12, MONO)
    sheet.text(306, 237, "Pelanggan dengan ID", 10, SANS, GRAY)
    sheet.text(559, 237, u.num(stats["Customers"]), 12, MONO, INK, "right")
    _timeline(sheet, df, dates)
    sheet.box(36, 457, 523, 60, PALE, 9)
    sheet.wrap(49, 478, ins.region_line(invoices, df, dates, countries), 494, 10, 14, INK, BOLD)
    if dates == ins.bounds(invoices) and not countries:
        products = d.load("products")
    else:
        products = d.product_totals(d.revision("daily"), dates, countries)
    sheet.text(36, 547, "Produk dengan nilai pembelian tertinggi", 14, BOLD)
    for x, txt, align in [
        (36, "KODE", "left"),
        (108, "NAMA PRODUK", "left"),
        (559, "NILAI PEMBELIAN", "right"),
    ]:
        sheet.text(x, 568, txt, 8, BOLD, TEAL, align)
    for j, row in enumerate(products.nlargest(5, "Revenue").itertuples()):
        y = 590 + j * 21
        sheet.box(36, y - 15, 523, 0.5, LINE)
        sheet.text(36, y, row.StockCode, 9, MONO, GRAY, limit=65)
        sheet.text(108, y, row.Description, 9.2, BOLD, limit=324)
        sheet.text(559, y, u.gbp(row.Revenue), 9.5, MONO, INK, "right")
    y = 705
    if countries:
        y = sheet.wrap(36, y, "Wilayah terpilih · " + ", ".join(countries), 522, 8.5, 11)
    text = "Total Revenue menjumlahkan kuantitas × harga produk. Pembatalan, retur, biaya, dan kode nonproduk dikeluarkan. Produk berharga nol tetap dihitung."
    if dates[1] == ins.bounds(invoices)[1]:
        text += " Data berakhir 9 Desember 2011 pukul 12.50."
    sheet.wrap(36, y + 5, text, 522, 9, 12)
    sheet.c.showPage()


def _models(sheet, invoices):
    profiles = ins.segment_summary()
    rule = ins.best_rule()
    n = invoices.Invoice.nunique()
    sheet.header(
        "Pola belanja dan pelanggan",
        u.span(ins.bounds(invoices)) + "   /   Seluruh histori   /   Semua wilayah",
        2,
    )
    sheet.text(36, 139, "Aturan produk dengan confidence tertinggi", 14, BOLD)
    sheet.wrap(36, 158, ins.evidence(rule, n), 522, 10)
    sheet.box(36, 175, 523, 78, "#F0F5F9", 10)
    sheet.text(50, 195, "PRODUK AWAL", 8.7, BOLD, TEAL)
    sheet.text(310, 195, "PRODUK PELENGKAP", 8.7, BOLD, TEAL)
    for x, text in [(50, rule.antecedents), (310, rule.consequents)]:
        for j, product in enumerate(d.items(text)):
            sheet.text(x, 216 + j * 16, product, 9.3, BOLD, limit=232)
    for i, (label, val, hint) in enumerate(
        [
            ("Confidence", u.pct(rule.confidence * 100, 2), "Dari struk dengan produk awal"),
            ("Support", u.pct(rule.support * 100, 3), "Dari seluruh struk"),
            ("Lift", u.num(rule.lift, 2) + "×", "Dibanding frekuensi dasar"),
        ]
    ):
        sheet.stat(36 + 178 * i, 264, 167, label, val, hint, i == 0)
    sheet.wrap(
        36,
        369,
        f"Apriori mencakup {u.num(n)} struk. Produk muncul dalam struk yang sama. Pola ini tidak membuktikan sebab-akibat.",
        520,
        9.7,
    )
    sheet.text(36, 416, "Siapa yang paling banyak berkontribusi?", 14, BOLD)
    sheet.box(36, 431, 523, 59, PALE, 9)
    sheet.wrap(49, 449, ins.segment_text(profiles), 493, 10, 14, INK, BOLD)
    for x, txt, align in [
        (36, "SEGMEN", "left"),
        (243, "JUMLAH", "right"),
        (360, "PANGSA PELANGGAN", "right"),
        (559, "PANGSA NILAI BELANJA", "right"),
    ]:
        sheet.text(x, 513, txt, 8, BOLD, TEAL, align)
    for j, (cid, row) in enumerate(profiles.iterrows()):
        y = 539 + 30 * j
        sheet.box(36, y - 17, 523, 0.6, LINE)
        sheet.box(36, y - 8, 9, 9, u.SEG_COLORS[cid], 2)
        sheet.text(52, y, u.NAMES[cid], 10, BOLD)
        sheet.text(243, y, u.num(row.Customer_Count), 10, MONO, INK, "right")
        sheet.text(360, y, u.pct(row.Customer_Share_Percent, 2), 10, MONO, INK, "right")
        sheet.box(386, y - 7, 107, 7, "#E6EDF2", 2)
        sheet.box(386, y - 7, 107 * row.ValueShare / 100, 7, TEAL)
        sheet.text(559, y, u.pct(row.ValueShare, 2), 10, MONO, INK, "right")
    sheet.wrap(
        36,
        659,
        f"Persentase nilai belanja dihitung dari {u.gbp(profiles.Value.sum())} milik {u.num(len(d.load('rfm')))} pelanggan ber-ID. Tim memakai empat kelompok untuk eksplorasi bisnis. Dua kelompok mencatat skor internal terbaik.",
        520,
        9.5,
    )
    sheet.text(36, 713, "Usulan untuk diuji", 12, BOLD)
    sheet.wrap(
        36,
        732,
        "Uji program loyalitas bagi pelanggan setia dan penawaran pembelian kedua bagi pembeli satu kali. Bandingkan hasilnya dengan kelompok yang tidak menerima penawaran.",
        520,
        10.2,
    )
    sheet.text(36, 778, "Tim   /   " + "   ·   ".join(ins.TEAM), 9, BOLD, TEAL, limit=520)
    sheet.c.showPage()


@st.cache_data(show_spinner=False, max_entries=12)
def make_pdf(dates, countries, versions):
    output = BytesIO()
    invoices = d.load("invoice")
    with _LOCK:
        sheet = Sheet(output)
        _sales(sheet, dates, countries, invoices)
        _models(sheet, invoices)
        sheet.c.save()
    return output.getvalue()


def bytes_for(dates, countries):
    keys = ("invoice", "products", "daily", "rules", "profiles", "rfm")
    return make_pdf(tuple(dates), tuple(countries), tuple(d.revision(k) for k in keys))


def download(dates, countries):
    try:
        data = bytes_for(dates, countries)
    except ImportError:
        st.warning("Untuk mengunduh PDF, pasang reportlab dari requirements.txt.")
        return
    except (OSError, d.DataIssue, ValueError):
        st.warning("PDF belum tersedia. Periksa folder font dan berkas data pada paket.")
        return
    st.download_button(
        "Unduh PDF",
        data,
        file_name=f"Online_Retail_{dates[0]}_{dates[1]}.pdf",
        key="pdf_summary",
        mime="application/pdf",
        on_click="ignore",
        icon=":material/picture_as_pdf:",
        width="stretch",
        help="Halaman pertama mengikuti tanggal dan wilayah yang ditampilkan. Halaman kedua memuat Apriori dan segmen dari seluruh histori.",
    )
