"""Ringkasan untuk web, presentasi, dan PDF. Tidak melatih ulang model."""

from datetime import date, timedelta

from . import data as d
from . import ui as u

TEAM = ("Evriza Ramadhan Maulana", "Akbar Kurnia Habibi", "Luthfi Adiyatma")
CUSTOM = "Rentang khusus"
FULL = "Seluruh periode"
MONTHS = [
    "",
    "Januari",
    "Februari",
    "Maret",
    "April",
    "Mei",
    "Juni",
    "Juli",
    "Agustus",
    "September",
    "Oktober",
    "November",
    "Desember",
]


def bounds(invoices):
    return invoices.InvoiceDate.min().date(), invoices.InvoiceDate.max().date()


def presets(limits):
    low, high = limits
    out = {FULL: limits}
    for year in (2010, 2011):
        a, b = max(low, date(year, 1, 1)), min(high, date(year, 12, 31))
        if b >= a:
            out[f"Tahun {year}"] = (a, b)
    for n in (30, 90):
        out[f"{n} hari terakhir"] = (max(low, high - timedelta(days=n - 1)), high)
    return out


def period(value, short=False):
    """Terjemahkan label untuk pembaca. Kunci periode di ekspor tetap asli."""
    label = str(value)
    if "Q" in label:
        year, q = label.split("Q")
        return f"{'K' if short else 'Kuartal '}{q} {year}"
    parts = label.split("-")
    if len(parts) == 3:
        return u.date_id(date.fromisoformat(label))
    y, m = parts
    return f"{(u.MONTHS if short else MONTHS)[int(m)]} {y}"


def region_name(countries):
    if not countries:
        return "Semua wilayah"
    return countries[0] if len(countries) == 1 else f"{len(countries)} wilayah"


def share(part, whole):
    return float(part / whole * 100) if whole else None


def top_month(frame, dates):
    months = d.trends(frame, dates, "M")
    eligible = months.loc[~months.Parsial & months.Revenue.notna()]
    if eligible.empty:
        return None
    best = eligible.loc[eligible.Revenue.idxmax()]
    return period(best.Periode), float(best.Revenue), len(eligible)


def region_line(invoices, frame, dates, countries):
    if frame.empty:
        return "Tidak ada transaksi pada pilihan ini."
    total = frame.Revenue.sum()
    if countries:
        world = d.subset(invoices, dates, ()).Revenue.sum()
        if not world:
            return "Total seluruh wilayah bernilai nol sehingga pangsa wilayah tidak dapat dihitung."
        return (
            f"{region_name(countries)} menyumbang {u.pct(share(total, world), 2)} dari "
            f"{u.gbp(world)} nilai pembelian seluruh wilayah pada periode yang sama."
        )
    if not total:
        return "Nilai pembelian nol. Pangsa wilayah tidak dihitung."
    sales = frame.groupby("Country").Revenue.sum()
    return (
        f"{sales.idxmax()} mencatat nilai pembelian tertinggi, yaitu {u.gbp(sales.max())} "
        f"atau {u.pct(share(sales.max(), total), 2)} dari total seluruh wilayah."
    )


def segment_summary():
    members = d.load("rfm")
    profile = d.load("profiles").sort_values("Cluster").set_index("Cluster")
    by = members.groupby("Cluster").Monetary.agg(["size", "sum"])
    if (
        set(profile.index) != set(u.NAMES)
        or set(by.index) != set(u.NAMES)
        or not (profile.Customer_Count == by["size"].reindex(profile.index)).all()
    ):
        raise d.DataIssue("Jumlah anggota tiap segmen berbeda dari ekspor profil tim.")
    total = by["sum"].sum()
    profile["Value"] = by["sum"]
    profile["ValueShare"] = by["sum"] / total * 100 if total else float("nan")
    return profile


def segment_text(profile):
    loyal, once = profile.loc[2], profile.loc[1]
    return (
        f"{u.pct(loyal.Customer_Share_Percent)} pelanggan termasuk segmen Pelanggan Setia. "
        f"Kelompok ini menyumbang {u.pct(loyal.ValueShare, 2)} dari nilai belanja seluruh pelanggan ber-ID. "
        f"Segmen Pembeli Satu Kali mencakup {u.pct(once.Customer_Share_Percent)} pelanggan dan menyumbang {u.pct(once.ValueShare, 2)} dari nilai belanja tersebut."
    )


def rule_counts(row, n):
    """Frekuensi asli dari proporsi presisi penuh dalam ekspor notebook."""
    both = round(row.support * n)
    return both, round(both / row.confidence)


def best_rule():
    rules = d.filter_rules(d.load("rules"))
    if rules.empty:
        raise d.DataIssue("Ekspor tidak memuat aturan yang memenuhi ambang awal tim.")
    return rules.iloc[0]


def codes(text):
    return " dan ".join(item.split(" - ", 1)[0] for item in d.items(text))


def evidence(row, n):
    both, base = rule_counts(row, n)
    return (
        f"Dari {u.num(base)} struk berisi produk {codes(row.antecedents)}, "
        f"{u.num(both)} juga memuat {codes(row.consequents)}."
    )


def next_steps():
    return {
        0: "Uji pengingat untuk mengajak pelanggan kembali berbelanja.",
        1: "Uji penawaran pembelian kedua dengan barang pelengkap.",
        2: "Uji manfaat program loyalitas bagi pelanggan yang rutin berbelanja.",
        3: "Uji paket produk terkait untuk mendorong pembelian berikutnya.",
    }
