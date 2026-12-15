"""Penjualan berdasarkan invoice. Filter pada modul ini tidak mengubah hasil model."""

import itertools
from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import data as d
from . import insights as ins
from . import kpi
from . import ui as u

METRICS = {"Nilai pembelian": "Revenue", "Transaksi": "Transactions", "Unit terjual": "Quantity"}
FORMATS = {
    "Revenue": u.gbp,
    "Transactions": u.num,
    "Quantity": u.num,
    "Customers": u.num,
    "AOV": u.gbp,
}
LABELS = {
    "Revenue": "Nilai pembelian",
    "Transactions": "Transaksi",
    "Quantity": "Unit terjual",
    "Customers": "Pelanggan",
    "AOV": "Rata-rata per invoice",
}
FREQ = {"Harian": "D", "Bulanan": "M", "Kuartalan": "Q"}


def reset_filters(bounds):
    st.session_state["scope"] = (bounds, ())
    for k in [
        "sales_dates",
        "sales_countries",
        "compare_A",
        "compare_B",
        "comparison",
        "sales_preset",
        "period_choice",
    ]:
        st.session_state.pop(k, None)


def apply_period(bounds):
    state = st.session_state
    name = state["sales_preset"]
    state["period_choice"] = name
    if name != ins.CUSTOM:
        dates = ins.presets(bounds)[name]
        state["scope"] = (dates, state["scope"][1])
        state.pop("sales_dates", None)


def manual_period():
    state = st.session_state
    state["period_choice"] = ins.CUSTOM
    state["sales_preset"] = ins.CUSTOM


def scope_widget(df, bounds, compare=False):
    state = st.session_state
    dates, countries = state.setdefault("scope", (bounds, ()))
    with st.sidebar:
        st.html('<div class="ori eyebrow">Filter penjualan</div>')
        if compare:
            st.caption(
                "Pilih tanggal A dan B di panel utama. Mode presentasi memakai periode A dan wilayah aktif."
            )
        else:
            choices = [*ins.presets(bounds), ins.CUSTOM]
            preset = st.selectbox(
                "Periode cepat",
                choices,
                index=choices.index(state.get("period_choice", ins.FULL)),
                key="sales_preset",
                on_change=apply_period,
                args=(bounds,),
                help="Periode 30 dan 90 hari dihitung mundur dari tanggal terakhir dataset, termasuk hari terakhir. Ubah tanggal untuk membuat rentang khusus.",
            )
            if preset in ("Tahun 2011", "30 hari terakhir", "90 hari terakhir"):
                st.caption("Sampai 9 Des 2011, hari terakhir dalam data.")
            pending = st.date_input(
                "Tanggal invoice",
                dates,
                min_value=bounds[0],
                max_value=bounds[1],
                format="DD/MM/YYYY",
                key="sales_dates",
                on_change=manual_period,
            )
            if pending and len(pending) == 2:
                dates = tuple(pending)
            else:
                st.info(
                    "Pilih kedua tanggal. Selama rentang belum lengkap, periode sebelumnya tetap dipakai."
                )
        selected = st.multiselect(
            "Negara / wilayah",
            sorted(df.Country.unique()),
            default=list(countries),
            placeholder="Semua wilayah",
            key="sales_countries",
        )
        countries = tuple(sorted(selected))
        state["scope"] = (dates, countries)
        st.button(
            "Atur ulang",
            icon=":material/refresh:",
            on_click=reset_filters,
            args=(bounds,),
            width="stretch",
        )
        st.caption("Otomatis berlaku di Penjualan. Kosongkan negara untuk melihat semua wilayah.")
    return dates, countries


def kpi_strip(df, all_df, dates, countries, bounds):
    stats = d.kpis(df)
    kpi.show(kpi.sales_cards(stats), dates, countries)
    prior = d.previous_period(dates)
    if not df.empty and prior[0] >= bounds[0]:
        baseline = d.subset(all_df, prior, countries)
        delta = d.growth(stats["Revenue"], baseline.Revenue.sum())
        if delta is not None:
            change = ("+" if delta > 0 else "") + u.pct(delta)
            st.caption(
                f"Total Revenue {change} dibandingkan {(dates[1] - dates[0]).days + 1} hari sebelumnya · {u.span(prior)}"
            )


def trend(df, dates):
    with u.panel("trend"):
        c1, c2 = st.columns([1.15, 1])
        label = c1.selectbox("Metrik tren", list(METRICS), key="trend_metric")
        grain = c2.selectbox("Interval", list(FREQ), index=1, key="grain")
        field = METRICS[label]
        view = d.trends(df, dates, FREQ[grain])
        valid = view.dropna(subset=[field])
        if valid.empty:
            st.info("Tidak ada invoice untuk periode ini.")
            return
        full = valid.loc[~valid.Parsial]
        peak = full.loc[full[field].idxmax()] if not full.empty else None
        y = view[field]
        labels = view.Periode.map(ins.period)
        tips = [
            f"{p}{' · parsial' if partial else ''}<br><b>{FORMATS[field](v)}</b>"
            for p, v, partial in zip(labels, y, view.Parsial)
        ]
        series = go.Scatter(
            x=view.Periode,
            y=y.mask(view.Parsial),
            connectgaps=False,
            mode="lines+markers",
            line={"color": u.TEAL, "width": 2.7},
            fill="tozeroy" if grain != "Harian" and not y.isna().any() else None,
            fillcolor="rgba(8,117,109,.07)",
            showlegend=False,
            marker={
                "size": [10 if v else (6 if len(view) < 55 else 3) for v in view.Parsial],
                "color": [u.AMBER if v else u.TEAL for v in view.Parsial],
                "symbol": ["diamond" if v else "circle" for v in view.Parsial],
            },
            text=tips,
            hovertemplate="%{text}<extra></extra>",
        )
        fig = go.Figure(series)
        # Segmen putus-putus membedakan ujung periode parsial dari observasi penuh.
        if view.Parsial.any():
            for i in range(1, len(view)):
                part = view.iloc[i - 1 : i + 1]
                if part.Parsial.any() and part[field].notna().all():
                    fig.add_scatter(
                        x=part.Periode,
                        y=part[field],
                        mode="lines",
                        showlegend=False,
                        line={"width": 2.5, "dash": "dot", "color": u.AMBER},
                        hoverinfo="skip",
                    )
            partial = view[view.Parsial]
            fig.add_scatter(
                x=partial.Periode,
                y=partial[field],
                mode="markers",
                showlegend=False,
                marker={"size": 11, "color": u.AMBER, "symbol": "diamond"},
                text=[tips[j] for j in partial.index],
                hovertemplate="%{text}<extra></extra>",
            )
        ticks = np.unique(np.linspace(0, len(view) - 1, min(len(view), 7), dtype=int))
        fig.update_xaxes(
            type="category",
            categoryorder="array",
            categoryarray=view.Periode.tolist(),
            tickvals=view.Periode.iloc[ticks].tolist(),
            ticktext=[ins.period(t, short=True) for t in view.Periode.iloc[ticks]],
            tickangle=-28 if len(view) > 4 else 0,
        )
        fig.update_yaxes(
            rangemode="tozero", tickprefix="£" if field == "Revenue" else "", tickformat="~s"
        )
        if peak is not None and len(full) > 1:
            st.markdown(
                f"**Puncak {label.lower()}** · {ins.period(peak.Periode)}  ·  {FORMATS[field](peak[field])}"
            )
        else:
            st.markdown(f"**{label}** · {grain.lower()}")
        event = u.show(fig, 290, key=f"trend_{field}_{grain}_{dates}_{len(df)}", select=True)
        if view.Parsial.any():
            parts = ", ".join(labels.loc[view.Parsial])
            u.note(
                f"Data {parts} hanya mencakup sebagian periode. Titik oranye ini tidak disertakan saat mencari puncak.",
                True,
            )
        if view[field].isna().any():
            st.caption("Celah menunjukkan periode tanpa invoice pada filter aktif.")
        if event and event.selection.points:
            chosen = [p.get("x") for p in event.selection.points]
            selected_rows = view.loc[view.Periode.isin(chosen)]
            if not selected_rows.empty:
                u.table(selected_rows.assign(Periode=selected_rows.Periode.map(ins.period)))
        with st.expander("Data tren dan unduhan"):
            u.table(view.assign(Periode=labels))
            u.download(view, "tren_penjualan")
            if st.toggle("Siapkan unduhan detail invoice"):
                u.download(df, "invoice_terfilter", "Unduh invoice terfilter")


def products_at(dates, countries, bounds):
    if dates == bounds and not countries:
        return d.load("products")
    with st.spinner("Merangkum produk per tanggal dan wilayah…"):
        return d.product_totals(d.revision("daily"), dates, countries)


def markets(df):
    out = (
        df.groupby("Country")
        .agg(
            Revenue=("Revenue", "sum"),
            Invoice_Count=("Invoice", "nunique"),
            Quantity=("Quantity", "sum"),
            Customers=("Customer_ID", "nunique"),
        )
        .reset_index()
    )
    total = out.Revenue.sum()
    out["Share_pct"] = out.Revenue / total * 100 if total else np.nan
    return out.sort_values("Revenue", ascending=False)


def overview(df, dates, countries, bounds, invoices):
    top = products_at(dates, countries, bounds)
    product = top.nlargest(1, "Revenue").iloc[0] if not top.empty else None
    region = ins.region_line(invoices, df, dates, countries)
    with st.container(key="sales_findings"):
        st.html(
            f'<div class="ori findings"><div class="eyebrow">Temuan sesuai filter</div><div>{u.esc(region)}</div>'
            + (
                f"<div>Produk dengan nilai pembelian tertinggi adalah <b>{u.esc(product.Description)}</b> ({u.gbp(product.Revenue)}).</div>"
                if product is not None and product.Revenue > 0
                else ""
            )
            + "</div>"
        )
    trend(df, dates)
    a, b = st.columns(2)
    with a, u.panel("leaders"):
        st.subheader("Produk teratas")
        option = st.radio(
            "Urutan produk",
            ["Nilai pembelian", "Unit terjual"],
            horizontal=True,
            label_visibility="collapsed",
        )
        field, fmt = ("Revenue", u.gbp) if option == "Nilai pembelian" else ("Quantity_Sold", u.num)
        products = top.nlargest(10, field)
        u.ranks(products, field, "Description", fmt, "StockCode")
    with b, u.panel("regions"):
        st.subheader("Wilayah teratas")
        ranked = markets(df)
        st.caption("Berdasarkan nilai pembelian produk dalam filter.")
        u.ranks(ranked.head(10), "Revenue", "Country", u.gbp)
        if len(ranked) == 1:
            stats = d.kpis(df)
            u.note(
                f"{u.num(stats['Transactions'])} struk dengan rata-rata {u.gbp(stats['AOV'])} per transaksi. "
                "Kosongkan pilihan wilayah untuk membandingkan negara lain."
            )
        elif countries and ranked.Revenue.sum():
            lead = ranked.iloc[0]
            st.caption(
                f"Di antara wilayah terpilih, {lead.Country} menyumbang {u.pct(lead.Share_pct, 2)} dari nilai pembelian."
            )


def time_detail(df):
    with u.panel("hour"):
        st.subheader("Kapan transaksi terjadi?")
        st.caption(
            "Jam mengikuti waktu invoice paling awal yang tercatat. Sel kosong menunjukkan tidak ada invoice."
        )
        grid = pd.crosstab(df.InvoiceDate.dt.dayofweek, df.InvoiceDate.dt.hour).reindex(
            index=range(7), columns=range(24), fill_value=0
        )
        days = ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]
        fig = go.Figure(
            go.Heatmap(
                z=grid.where(grid > 0).values,
                x=list(range(24)),
                y=days,
                colorscale=["#E2F4F0", "#52ADA4", "#075C59"],
                colorbar={"thickness": 10},
                hoverongaps=False,
                hovertemplate="%{y}, pukul %{x}:00<br>%{z} invoice<extra></extra>",
            )
        )
        fig.update_yaxes(autorange="reversed", tickmode="array", tickvals=days, ticktext=days)
        fig.update_xaxes(title="Jam invoice", dtick=2)
        u.show(fig, 280)
        hours = (
            df.groupby(df.InvoiceDate.dt.hour)
            .agg(Invoice=("Invoice", "nunique"), Revenue=("Revenue", "sum"))
            .reset_index()
        )
        hours.rename(columns={"InvoiceDate": "Jam"}, inplace=True)
        st.caption("Total invoice per jam selama periode terpilih")
        u.show(
            go.Figure(
                go.Bar(
                    x=hours.Jam,
                    y=hours.Invoice,
                    marker_color=u.BLUE,
                    hovertemplate="Pukul %{x}:00 · %{y} invoice<extra></extra>",
                )
            ).update_xaxes(range=[-0.5, 23.5], dtick=2),
            210,
        )
        u.download(hours, "transaksi_per_jam")
    with u.panel("hist"):
        st.subheader("Distribusi nilai invoice")
        log = st.toggle("Gunakan skala log1p untuk melihat nilai kecil", value=True)
        x = np.log1p(df.Revenue) if log else df.Revenue
        counts, edges = np.histogram(x, bins=45)
        raw = np.expm1(edges) if log else edges
        labels = [f"{u.gbp(a)} – {u.gbp(b)}" for a, b in itertools.pairwise(raw)]
        fig = go.Figure(
            go.Bar(
                x=(edges[1:] + edges[:-1]) / 2,
                y=counts,
                width=np.diff(edges) * 0.97,
                marker_color=u.TEAL,
                text=labels,
                hovertemplate="%{text}<br>%{y} invoice<extra></extra>",
            )
        )
        fig.update_xaxes(title="log1p(nilai invoice dalam GBP)" if log else "Nilai invoice (£)")
        fig.update_yaxes(title="Invoice")
        u.show(fig, 260)
        st.caption(
            f"Median {u.gbp(df.Revenue.median())} · Maksimum {u.gbp(df.Revenue.max())} · Semua invoice dipertahankan."
        )
        st.caption("Rentang pada tooltip dikembalikan ke GBP. Skala hanya mengubah visualisasi.")


def compare(df, countries, bounds):
    period_a = (max(bounds[0], bounds[1] - timedelta(days=89)), bounds[1])
    prior = d.previous_period(period_a)
    period_b = prior if prior[0] >= bounds[0] else bounds
    period_a, period_b = st.session_state.get("comparison", (period_a, period_b))
    with u.panel("compare_periods"):
        st.subheader("Bandingkan periode A dengan B")
        st.caption("Kedua rentang mengikuti wilayah di sidebar. Tanggal awal dan akhir ikut dihitung.")
        a, b = st.columns(2)
        aa, bb = [
            col.date_input(
                label,
                default,
                key="compare_" + label[-1],
                min_value=bounds[0],
                max_value=bounds[1],
                format="DD/MM/YYYY",
            )
            for col, label, default in [(a, "Periode A", period_a), (b, "Periode B", period_b)]
        ]
        if len(aa) == len(bb) == 2:
            st.session_state["comparison"] = (tuple(aa), tuple(bb))
        if len(aa) != 2 or len(bb) != 2:
            st.info("Pilih tanggal mulai dan selesai untuk kedua periode.")
            return
        na, nb = (aa[1] - aa[0]).days + 1, (bb[1] - bb[0]).days + 1
        st.caption(f"A mencakup {na} hari · B mencakup {nb} hari")
        if bounds[1] in (aa[1], bb[1]):
            st.caption("Tanggal 9 Des 2011 hanya teramati hingga pukul 12.50.")
        if na != nb:
            u.note(
                "Durasi berbeda. Angka adalah total per periode dan tidak disetarakan per hari.", True
            )
        if max(aa[0], bb[0]) <= min(aa[1], bb[1]):
            u.note("Periode tumpang tindih. Sebagian invoice dapat dihitung pada kedua periode.", True)
        af, bf = [d.subset(df, x, countries) for x in (aa, bb)]
        ka, kb = d.kpis(af), d.kpis(bf)
        kpi.show(
            [
                kpi.metric("Total Revenue · A", ka["Revenue"], u.span(aa), money=True),
                kpi.metric("Total Revenue · B", kb["Revenue"], u.span(bb), money=True),
            ],
            (*aa, *bb),
            countries,
            key="compare_counter",
        )
        if af.empty or bf.empty:
            st.warning(
                "Salah satu periode tidak memiliki invoice. Sesuaikan rentang atau wilayah sebelum membandingkan."
            )
            return
        changes = {k: d.growth(ka[k], kb[k]) for k in ka}
        display = pd.DataFrame(
            [
                {
                    "Metrik": LABELS[k],
                    "A": FORMATS[k](v),
                    "B": FORMATS[k](kb[k]),
                    "Perubahan": u.pct(changes[k], 2),
                }
                for k, v in ka.items()
            ]
        )
        u.table(display)
        st.caption("Perubahan = (A − B) / |B| × 100%. Tanda — berarti nilai B nol.")
        raw = pd.DataFrame(
            {
                "Metrik": ka.keys(),
                "A": ka.values(),
                "B": kb.values(),
                "Perubahan_pct": changes.values(),
            }
        )
        u.download(
            raw.assign(
                A_mulai=aa[0],
                A_akhir=aa[1],
                B_mulai=bb[0],
                B_akhir=bb[1],
                Wilayah=" | ".join(countries) or "Semua",
            ),
            "perbandingan_periode",
        )


def product_detail(df, dates, countries, bounds, invoices):
    with u.panel("compare_products"):
        st.subheader("Peringkat dan kontribusi produk")
        products = products_at(dates, countries, bounds)
        query = st.text_input("Cari kode atau nama produk", placeholder="Contoh 22423 atau REGENCY")
        if query.strip():
            products = d.search_rows(products, ["StockCode", "Description"], query)
            kpi.show(
                [
                    kpi.metric(
                        "Nilai produk yang cocok",
                        products.Revenue.sum(),
                        f"{u.num(len(products))} kode produk · GBP",
                        money=True,
                    ),
                    kpi.metric(
                        "Unit yang cocok", products.Quantity_Sold.sum(), "Total unit hasil pencarian"
                    ),
                ],
                dates,
                countries,
                key="product_counter",
                query=query.strip(),
            )
            st.caption(
                "Dua kartu ini mengikuti pencarian produk. Ringkasan di atas tetap mencakup seluruh invoice pada tanggal dan wilayah aktif."
            )
        if products.empty:
            st.info("Produk tidak ditemukan. Hapus kata pencarian atau perluas filter.")
        else:
            c1, c2, c3 = st.columns([1.3, 1.1, 1])
            field = c1.selectbox(
                "Urutkan menurut",
                ["Revenue", "Quantity_Sold"],
                format_func=lambda x: "Nilai pembelian" if x == "Revenue" else "Unit terjual",
            )
            order = c2.selectbox("Urutan", ["Tertinggi", "Terendah"])
            n = c3.slider("Jumlah produk", 5, 30, 10)
            ranked = products.sort_values([field, "StockCode"], ascending=[order == "Terendah", True])
            st.caption(
                f"{u.num(len(products))} produk sesuai · Panjang batang relatif terhadap nilai terbesar dalam daftar."
            )
            u.ranks(
                ranked.iloc[:n],
                field,
                "Description",
                u.gbp if field == "Revenue" else u.num,
                "StockCode",
            )
            detail = products.sort_values("Revenue", ascending=False).copy()
            total = detail.Revenue.sum()
            if total:
                detail["Revenue_Share"] = detail.Revenue / total * 100
                detail["Cumulative_Share"] = detail.Revenue_Share.cumsum()
                u.note(
                    f"Dari {u.num(len(detail))} produk dalam hasil pencarian, {min(10, len(detail))} teratas menyumbang "
                    f"{u.pct(detail.Revenue_Share.head(10).sum())} dan {min(20, len(detail))} teratas menyumbang "
                    f"{u.pct(detail.Revenue_Share.head(20).sum())} dari nilai pembelian hasil tersebut."
                )
                line = go.Figure(
                    go.Scatter(
                        x=np.arange(1, len(detail) + 1),
                        y=detail.Cumulative_Share,
                        line_color=u.TEAL,
                        mode="lines+markers" if len(detail) < 15 else "lines",
                        hovertemplate="Peringkat 1–%{x}<br>Kumulatif %{y:.2f}%<extra></extra>",
                    )
                )
                line.update_yaxes(range=[0, 105], ticksuffix="%")
                line.update_xaxes(title="Jumlah produk teratas menurut nilai pembelian")
                u.show(line, 235)
            else:
                st.caption("Pangsa tidak dihitung ketika total pembelian nol.")
            with st.expander("Tabel produk dan kontribusi"):
                u.table(detail)
                u.download(detail, "produk_terfilter")
            st.subheader("Tren produk per bulan")
            mapping = dict(zip(detail.StockCode, detail.Description))
            codes = st.multiselect(
                "Pilih hingga enam produk",
                list(mapping),
                default=list(mapping)[:3],
                max_selections=6,
                format_func=lambda k: f"{k} · {mapping[k]}",
            )
            if codes:
                series = d.product_series(d.revision("daily"), dates, countries, tuple(codes))
                months = pd.period_range(*dates, freq="M").astype(str)
                names = [ins.period(m, short=True) for m in months]
                fig = go.Figure()
                for idx, code in enumerate(codes):
                    line = series[series.StockCode == code].set_index("Date")[field].reindex(months)
                    fig.add_scatter(
                        x=names,
                        y=line,
                        mode="markers+lines",
                        name=code,
                        marker={"symbol": idx, "color": u.COLORS[idx]},
                        line_color=u.COLORS[idx],
                        text=[u.gbp(x) if field == "Revenue" else u.num(x) for x in line],
                        hovertemplate="%{x}<br>%{text}<extra>" + u.esc(code) + "</extra>",
                    )
                fig.update_xaxes(type="category", nticks=7)
                fig.update_yaxes(
                    title="Nilai pembelian (£)" if field == "Revenue" else "Unit terjual",
                    rangemode="tozero",
                )
                u.show(fig)
                st.caption(
                    "Celah berarti tidak ada catatan untuk produk pada bulan tersebut. Rentang mengikuti tanggal aktif."
                )
                u.download(series, "tren_produk")
    with u.panel("markets"):
        st.subheader("Kinerja wilayah")
        view = markets(df)
        # Pertahankan Share_pct asli pada CSV dan pisahkan penyebut seluruh wilayah.
        world = d.subset(invoices, dates, ()).Revenue.sum()
        view["Global_share_pct"] = view.Revenue / world * 100 if world else np.nan
        columns = {
            "Country": "Wilayah",
            "Revenue": "Nilai pembelian",
            "Global_share_pct": "Pangsa global",
            "Share_pct": "Pangsa dalam pilihan",
            "Invoice_Count": "Transaksi",
            "Quantity": "Unit",
            "Customers": "Pelanggan ber-ID",
        }
        if countries:
            st.caption(
                "Pangsa global memakai seluruh wilayah pada tanggal yang sama. Pangsa dalam pilihan hanya memakai wilayah terpilih. Pencarian produk tidak memengaruhi tabel ini."
            )
        else:
            columns.pop("Share_pct")
            st.caption(
                "Pangsa global memakai seluruh wilayah pada tanggal yang sama. Pencarian produk tidak memengaruhi tabel ini."
            )
        u.table(
            view[list(columns)].rename(columns=columns),
            formats={
                "Pangsa global": "%.2f%%",
                "Pangsa dalam pilihan": "%.2f%%",
                "Nilai pembelian": "£%.2f",
            },
        )
        u.download(view, "wilayah")


def render():
    invoices = d.load("invoice")
    bounds = ins.bounds(invoices)
    options = ["Ringkasan", "Pola waktu", "Produk & wilayah", "Bandingkan periode"]
    is_compare = st.session_state.get("sections_sales") == options[-1]
    dates, countries = scope_widget(invoices, bounds, is_compare)
    region = ins.region_name(countries)
    u.header(
        "Kinerja penjualan",
        "",
        f"{'Dua periode' if is_compare else u.span(dates)} · {region}",
        "Penjualan",
    )
    sub = u.navtabs(options, "sales")
    if len(countries) > 1:
        st.caption("Wilayah aktif · " + ", ".join(countries))
    if sub == options[-1]:
        compare(invoices, countries, bounds)
        return
    filtered = d.subset(invoices, dates, countries)
    kpi_strip(filtered, invoices, dates, countries, bounds)
    if filtered.empty:
        st.info("Tidak ada invoice untuk kombinasi ini. Pilih rentang lain atau atur ulang filter.")
        st.button("Tampilkan semua transaksi", on_click=reset_filters, args=(bounds,))
        return
    from . import report

    guide, export = (
        st.columns([3, 1], vertical_alignment="center") if u.guide_on() else (None, st.container())
    )
    with export:
        report.download(dates, countries)
    if u.guide_on():
        with guide.expander("Cara membaca angka penjualan", icon=":material/help_outline:"):
            st.markdown(
                "1. Pilih tanggal awal dan akhir di menu samping. Pilih negara bila perlu. Kartu langsung mengikuti pilihan itu.\n"
                "2. Baca **Total Revenue** sebagai jumlah nilai produk yang dibeli. Contohnya, dua barang seharga £3 masing-masing menambah £6.00. Biaya dan retur dikeluarkan.\n"
                "3. Satu struk (invoice) bisa memuat banyak barang. **Rata-rata per invoice** adalah total nilai pembelian dibagi jumlah struk.\n"
                "4. Buka **Pola waktu** untuk mencari waktu ramai atau **Produk & wilayah** untuk melihat produk terlaris. Pencarian produk hanya menyaring rincian produk."
            )
    if dates[1] == bounds[1]:
        st.caption(
            "Batas observasi 9 Desember 2011 pukul 12.50. Desember 2011 hanya mencakup sembilan hari."
        )
    if sub == options[0]:
        overview(filtered, dates, countries, bounds, invoices)
    elif sub == options[1]:
        time_detail(filtered)
    else:
        product_detail(filtered, dates, countries, bounds, invoices)
