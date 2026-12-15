"""Apriori, eksplorasi aturan dan simulasi keranjang berbasis ekspor tim."""

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import data as d
from . import ui as u

DEFAULT = (0.005, 0.30, 1.0, None)
ORDER = ["Rekomendasi", "Semua aturan", "Simulasi", "Itemset"]


def reset_rules():
    st.session_state["threshold"] = DEFAULT
    for key in ["ar_a", "ar_s", "ar_c", "ar_l"]:
        st.session_state.pop(key, None)


def filters(rules, compact=False):
    """Satu set kriteria disimpan untuk tiga tampilan, termasuk simulasi."""
    state = st.session_state
    s, c, lift_min, a = state.setdefault("threshold", DEFAULT)
    options = sorted(rules.antecedents.unique())
    title = "Atur kriteria rekomendasi"
    with st.expander(title, icon=":material/tune:") if compact else u.panel("rule_controls"):
        if not compact:
            st.subheader(title)
        if u.guide_on():
            st.caption(
                "Untuk mencoba, biarkan pengaturan awal. Geser ke kanan untuk memperketat syarat. "
                "Pilihan ini berlaku juga di Semua aturan dan Simulasi."
            )
        c1, c2, c3, c4 = st.columns([2.1, 1.1, 1.15, 1])
        a = c1.selectbox(
            "Item utama (A)",
            [None, *options],
            index=options.index(a) + 1 if a in options else 0,
            key="ar_a",
            format_func=lambda x: x or "Semua item",
            help="Pilih satu produk atau satu kombinasi lengkap di sisi kiri aturan. Tanda | berarti semua produk itu harus ada.",
        )
        max_support = math.ceil(rules.support.max() * 1000) / 1000
        s = round(
            c2.slider(
                "Minimum Support",
                DEFAULT[0],
                max_support,
                s,
                step=0.0001,
                format="%.4f",
                key="ar_s",
                help="Bagian dari seluruh struk yang memuat A dan B. Batas model tim adalah 0.0050 atau 0.5%.",
            ),
            4,
        )
        c = round(
            c3.slider(
                "Minimum Confidence",
                DEFAULT[1],
                1.0,
                c,
                step=0.01,
                format="%.2f",
                key="ar_c",
                help="Bagian dari struk berisi A yang juga memuat B. Nilai 0.30 berarti 30%.",
            ),
            2,
        )
        lift_min = c4.slider(
            "Minimum Lift",
            1.0,
            float(math.ceil(rules.lift.max())),
            lift_min,
            step=0.5,
            format="%.2f",
            key="ar_l",
            help="Perbandingan dengan kemunculan B secara umum. Model tim hanya memuat lift di atas 1.",
        )
        state["threshold"] = (s, c, lift_min, a)
        chosen = d.filter_rules(rules, s, c, lift_min, a)
        summary, reset = st.columns([3, 1], vertical_alignment="center")
        summary.caption(
            f"{u.num(len(chosen))} dari {u.num(len(rules))} aturan · Support ≥ {u.pct(s * 100, 2)} · "
            f"Confidence ≥ {u.pct(c * 100)} · Lift {'> 1' if lift_min == 1 else '≥ ' + u.num(lift_min, 2)}×"
        )
        reset.button(
            "Atur ulang aturan", icon=":material/refresh:", on_click=reset_rules, width="stretch"
        )
    if compact and state["threshold"] != DEFAULT:
        st.caption(
            f"Filter aktif · {u.num(len(chosen))} aturan tersisa"
            + (f" · Produk awal {a}" if a else "")
        )
    return chosen


def explain_terms():
    st.subheader("Memahami Support, Confidence, dan Lift")
    st.caption(
        "Bayangkan ada 100 struk. Sepuluh struk memuat roti, 30 memuat selai, dan 6 memuat keduanya."
    )
    terms = [
        (
            "Support",
            "Seberapa sering keduanya dibeli bersama?",
            "Dari 100 struk, 6 memuat roti dan selai. Jadi, kedua barang itu muncul bersama pada 6% dari seluruh struk.",
        ),
        (
            "Confidence",
            "Jika ada roti di struk, seberapa sering ada selai juga?",
            "Perhatikan hanya 10 struk berisi roti. Ada 6 yang juga memuat selai. Hasilnya 6 dari 10, atau 60%.",
        ),
        (
            "Lift",
            "Seberapa kuat kaitannya dibanding biasanya?",
            "Selai muncul pada 30% dari semua struk dan 60% dari struk berisi roti. Perbandingannya 60% ÷ 30% = 2 kali.",
        ),
    ]
    blocks = [
        f'<article class="term"><div class="eyebrow">{label}</div><b>{title}</b>'
        f'<div class="small">{body}</div></article>'
        for label, title, body in terms
    ]
    st.html('<div class="ori wrap"><div class="terms">' + "".join(blocks) + "</div></div>")


def start_rule(items):
    set_basket(items)
    u.jump("rules", "Simulasi")


def explain_match(row):
    # Angka pada ekspor adalah proporsi dengan presisi penuh per kombinasi.
    # Kembalikan jumlah struk terdekat untuk membantu membaca penyebut asli.
    n = d.load("invoice").Invoice.nunique()
    both = round(row.support * n)
    with_a = round(both / row.confidence)

    def codes(name):
        return " dan ".join(x.split(" - ", 1)[0] for x in d.items(name))

    u.note(
        f"Dari {u.num(with_a)} struk berisi produk {codes(row.antecedents)}, "
        f"{u.num(both)} juga memuat {codes(row.consequents)}. Itulah arti confidence {u.pct(row.confidence * 100, 2)}. "
        f"Jika dihitung dari seluruh {u.num(n)} struk, kombinasi lengkap ini muncul pada {u.pct(row.support * 100, 3)} struk."
    )


def top_rules(chosen):
    st.subheader("Tiga rekomendasi teratas" if len(chosen) >= 3 else "Rekomendasi yang sesuai")
    st.caption(
        "Diurutkan menurut confidence, lalu lift dan support. Produk yang sama bisa muncul untuk kombinasi awal yang berbeda."
    )
    if u.guide_on():
        st.caption(
            "Pilih “Coba di keranjang” untuk mengisi keranjang dengan produk awal pada kartu itu. Isi simulasi sebelumnya akan diganti."
        )
    for i, (col, (_, row)) in enumerate(
        zip(st.columns(min(3, len(chosen))), chosen.head(3).iterrows()), start=1
    ):
        items = d.items(row.antecedents)
        primary = " + ".join(u.esc(item) for item in items)
        extra = " + ".join(u.esc(item) for item in d.items(row.consequents))
        with col, u.panel(f"pick_{i}"):
            st.html(
                f'<div class="ori pick"><div class="eyebrow">Rekomendasi {i}</div>'
                f'<strong>{extra}</strong><div class="small">Jika membeli {primary}</div>'
                f'<div class="pick-data"><span>Confidence <b>{u.pct(row.confidence * 100)}</b></span>'
                f"<span>Lift <b>{u.num(row.lift, 2)}×</b></span>"
                f"<span>Support <b>{u.pct(row.support * 100, 3)}</b></span></div></div>"
            )
            st.button(
                "Coba di keranjang",
                key=f"try_{i}",
                width="stretch",
                on_click=start_rule,
                args=(items,),
                icon=":material/add_shopping_cart:",
                help=f"Ganti isi keranjang dengan produk awal rekomendasi {i}.",
            )
    if u.guide_on():
        st.subheader("Cara membaca rekomendasi pertama")
        explain_match(chosen.iloc[0])


def rule_card(row, index):
    a = row["antecedents"]
    b = row["consequents"]
    add = row["Tambahan"]

    def listing(text):
        return "<br>+ ".join(u.esc(item) for item in d.items(text))

    extra = ('<div class="small">Kombinasi B lengkap · ' + listing(b) + "</div>") if add != b else ""
    with u.panel(f"ar_{index}"):
        st.html(
            f'<div class="ori"><div class="rec"><div><div class="eyebrow">Produk awal · A</div>'
            f'<strong>{listing(a)}</strong></div><div class="arr" aria-hidden="true">→</div>'
            f'<div><div class="eyebrow">Usulan {index + 1} · Produk tambahan</div>'
            f"<strong>{listing(add)}</strong>{extra}</div></div>"
            f'<div class="evidence"><span>Confidence <b>{u.pct(row["confidence"] * 100, 2)}</b></span>'
            f"<span>Support <b>{u.pct(row['support'] * 100, 3)}</b></span>"
            f"<span>Lift <b>{u.num(row['lift'], 2)}×</b></span></div></div>"
        )


def set_basket(values):
    st.session_state["bag"] = list(dict.fromkeys(values))
    st.session_state["bag_input"] = st.session_state["bag"].copy()
    st.session_state["done"] = False
    st.session_state.pop("added", None)


def add_products(current, new):
    set_basket([*current, *new])
    st.session_state["added"] = list(new)


def remember():
    st.session_state["bag"] = st.session_state["bag_input"].copy()
    st.session_state["done"] = False
    st.session_state.pop("added", None)


def finish_simulation():
    st.session_state["done"] = True


def simulate(rules, chosen):
    state = st.session_state
    options = sorted(
        {
            piece
            for field in ("antecedents", "consequents")
            for name in rules[field].unique()
            for piece in d.items(name)
        }
    )
    if "bag_input" not in state:
        state["bag_input"] = [v for v in state.get("bag", []) if v in options]
    example = d.items(chosen.iloc[0].antecedents) if not chosen.empty else ()
    example_text = " dan ".join(item.split(" - ", 1)[0] for item in example)
    st.subheader("Simulasi keranjang")
    u.steps(
        [
            (
                "Isi keranjang",
                "Klik Isi contoh. Untuk mengisi sendiri, ketik kode barang dan pilih namanya satu per satu.",
            ),
            (
                "Lihat usulan",
                "Lihat barang yang sering dibeli bersama. Klik Tambahkan usulan 1 jika cocok.",
            ),
            (
                "Periksa dan selesai",
                "Periksa daftar barang, lalu klik Selesaikan simulasi. Tidak ada pesanan yang dikirim.",
            ),
        ],
        active=3 if state.get("done") or state.get("added") else (2 if state["bag_input"] else 1),
    )
    with u.panel("bag"):
        selected = st.multiselect(
            "Produk dalam keranjang",
            options,
            key="bag_input",
            on_change=remember,
            placeholder="Ketik kode atau nama produk, lalu pilih dari daftar",
            help="Pilih satu per satu. Klik × pada produk untuk menghapusnya. Daftar ini hanya memuat produk yang ada di aturan Apriori.",
        )
        if u.guide_on() and not selected and example:
            st.caption(
                f"Untuk latihan, klik Isi contoh. Aplikasi akan memasukkan {example_text} dan langsung mencari pelengkapnya."
            )
        with st.container(horizontal=True):
            st.button(
                "Isi contoh",
                on_click=set_basket,
                args=(example,),
                disabled=not example,
                icon=":material/playlist_add:",
                type="secondary" if selected else "primary",
                help="Ganti isi keranjang dengan produk awal pada aturan teratas.",
            )
            st.button("Kosongkan", on_click=set_basket, args=([],), disabled=not selected)
            st.button(
                "Selesaikan simulasi",
                on_click=finish_simulation,
                disabled=not selected or state.get("done", False),
                type="primary" if selected else "secondary",
                icon=":material/check:",
            )
        if state.get("done") and selected:
            st.success(
                f"Simulasi selesai dengan {len(selected)} jenis produk. Tidak ada transaksi yang dibuat."
            )
            for index, product in enumerate(selected, 1):
                st.html(f'<div class="ori"><b>{index}.</b> {u.esc(product)}</div>')
            st.caption("Klik Kosongkan untuk memulai lagi, atau ubah daftar untuk melanjutkan.")
            return
        if state.get("added"):
            st.success("Ditambahkan ke keranjang · " + " + ".join(state["added"]))
        if selected:
            st.caption(
                f"{len(selected)} jenis produk di keranjang. Klik × untuk menghapus produk. Simulasi tidak membuat pesanan."
            )
    if not selected or chosen.empty:
        return
    results = d.matches(chosen, selected)
    if results.empty:
        st.info(
            "Belum ada pelengkap baru. Semua barang pada sisi A harus dipilih, dan barang yang sudah ada tidak diusulkan lagi. Coba Isi contoh atau longgarkan kriteria rekomendasi."
        )
        return
    st.subheader(f"Pelengkap yang cocok · {u.num(len(results))}")
    st.caption(
        "Maksimal lima usulan ditampilkan. Angka pada kartu merujuk pada kombinasi lengkap A dan B di struk yang sama."
    )
    for i, (_, row) in enumerate(results.head(5).iterrows()):
        rule_card(row, i)
        if i == 0 and u.guide_on():
            explain_match(row)
        st.button(
            "Tambahkan usulan " + str(i + 1),
            key=f"add_{i}",
            on_click=add_products,
            args=(selected, d.items(row.Tambahan)),
            icon=":material/add_shopping_cart:",
        )
    u.download(results, "hasil_simulasi", "Unduh semua usulan")


def explore(chosen):
    query = st.text_input("Cari pada kedua sisi aturan", placeholder="Misalnya THYME atau 22916")
    if query:
        chosen = d.search_rows(chosen, ["antecedents", "consequents"], query)
    if chosen.empty:
        st.info("Tidak ada aturan yang cocok dengan pencarian ini.")
        return
    with u.panel("ar_scatter"):
        st.subheader("Sebaran aturan")
        st.caption(
            "Satu titik mewakili satu aturan. Pilih titik atau area grafik untuk memeriksa tabel di bawah."
        )
        fig = go.Figure(
            go.Scattergl(
                x=chosen.support * 100,
                y=chosen.confidence * 100,
                mode="markers",
                marker={
                    "color": chosen.lift,
                    "colorscale": ["#3565A6", "#08756D", "#A25208"],
                    "size": 7,
                    "opacity": 0.72,
                    "colorbar": {"title": "Lift", "thickness": 10},
                },
                customdata=chosen.index.tolist(),
                hovertemplate="Support %{x:.3f}%<br>Confidence %{y:.2f}%<br>Lift %{marker.color:.2f}×<extra></extra>",
            )
        )
        fig.update_layout(dragmode="select")
        fig.update_xaxes(title="Support (%)")
        fig.update_yaxes(title="Confidence (%)")
        event = u.show(fig, 320, key="ar_map_" + str(hash(tuple(chosen.index))), select=True)
        if event and event.selection.points:
            idx = [p.get("customdata") for p in event.selection.points]
            chosen = chosen[chosen.index.isin(idx)]
    st.caption(
        f"{u.num(len(chosen))} aturan · CSV menyimpan support dan confidence sebagai proporsi 0–1."
    )
    view = chosen.rename(
        columns={"antecedents": "Produk awal (A)", "consequents": "Pelengkap (B)"}
    ).copy()
    view[["support", "confidence"]] *= 100
    view.rename(
        columns={"support": "Support (%)", "confidence": "Confidence (%)", "lift": "Lift"},
        inplace=True,
    )
    u.table(view, 445, {"Support (%)": "%.3f", "Confidence (%)": "%.2f", "Lift": "%.2f"})
    u.download(chosen, "aturan_terfilter", "Unduh aturan yang tampil")


def itemsets():
    sets = d.load("sets").copy()
    sets["Item"] = sets.itemsets.map(lambda x: len(d.items(x)))
    st.caption("Daftar itemset memakai seluruh ekspor Apriori, terpisah dari filter aturan A → B.")
    c1, c2 = st.columns([1, 2])
    size = c1.selectbox("Panjang itemset", [1, 2, 3], index=1)
    query = c2.text_input("Nama atau kode", placeholder="Cari kombinasi produk")
    view = d.search_rows(sets.loc[sets.Item == size], ["itemsets"], query).sort_values(
        "support", ascending=False
    )
    if view.empty:
        st.info("Tidak ada itemset yang cocok.")
        return
    st.caption(f"{u.num(len(view))} kombinasi · Urutan menurut support tertinggi.")
    u.table(
        pd.DataFrame({"Produk": view.itemsets, "Support (%)": view.support * 100}),
        440,
        {"Support (%)": "%.3f"},
    )
    u.download(view, "frequent_itemsets")


def render():
    rules = d.load("rules")
    u.header(
        "Pola belanja bersama",
        "A → B berarti struk yang memuat produk A juga sering memuat produk B. Pola ini tidak membuktikan urutan pembelian atau sebab-akibat.",
        "Apriori · Seluruh histori",
        "Keranjang",
    )
    sub = u.navtabs(ORDER, "rules")
    if sub == ORDER[3]:
        if u.guide_on():
            st.caption(
                "Itemset adalah kumpulan produk dalam satu struk. Pilih panjang 2 untuk mencari pasangan produk, lalu baca persentase kemunculannya."
            )
        itemsets()
        return
    if sub == ORDER[0] and u.guide_on():
        explain_terms()
    chosen = filters(rules, compact=(sub == ORDER[2]))
    if chosen.empty:
        st.warning(
            "Tidak ada aturan yang memenuhi kriteria. Turunkan ambang atau hapus pilihan produk awal."
        )
        st.button("Kembalikan ambang awal", on_click=reset_rules)
        if sub != ORDER[2]:
            return
    if sub == ORDER[0]:
        top_rules(chosen)
    elif sub == ORDER[1]:
        if u.guide_on():
            st.caption(
                "Cari nama barang di bawah ini. Titik yang semakin tinggi menunjukkan confidence lebih besar. Titik di kanan lebih sering muncul dalam seluruh struk."
            )
        explore(chosen)
    else:
        simulate(rules, chosen)
    if sub != ORDER[0] or not u.guide_on():
        with st.expander("Contoh sederhana dengan roti dan selai"):
            explain_terms()
    with st.expander("Rumus dan batas analisis Apriori"):
        st.markdown(
            "**Support** = P(A ∩ B). Penyebutnya 41,356 invoice produk, termasuk 5,016 invoice dengan satu produk unik.\n\n"
            "**Confidence** = P(B | A). Penyebutnya hanya invoice yang memuat semua produk A.\n\n"
            "**Lift** = P(B | A) / P(B). Angka di atas 1 menunjukkan asosiasi positif. "
            "Periksa juga support karena asosiasi kuat dapat terjadi pada produk langka.\n\n"
            "Model tim memakai support ≥ 0.5% (minimal 207 invoice), confidence ≥ 30%, lift > 1 dan panjang itemset maksimal 3. "
            "Baris harga nol dipertahankan. Filter hanya menyaring hasil model yang telah dihitung tim."
        )
