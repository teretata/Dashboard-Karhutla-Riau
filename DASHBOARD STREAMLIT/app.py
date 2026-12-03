# =============================================================================
# DASHBOARD INTERAKTIF KARHUTLA PROVINSI RIAU (2021-2025)
# PETA HOTSPOT + LISA + NNA + LOCAL MORAN'S I + RANDOM FOREST
# =============================================================================

from pathlib import Path
import csv
import io
import re
import warnings
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
st.write("STREAMLIT VERSION:", st.__version__)

try:
    import geopandas as gpd
except ImportError:
    gpd = None


warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Dashboard Karhutla Riau",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =============================================================================
# TEMA
# =============================================================================

GREEN = "#173D32"
GREEN2 = "#285B48"
GREEN3 = "#648C70"
PALE = "#E8F0E9"
BG = "#F5F7F4"
TEXT = "#24352B"
BLACK = "#111111"
MUTED = BLACK          
BORDER = "#DDE5DD"

RED = "#B94A48"
BLUE = "#4A779D"
ORANGE = "#D99035"
PURPLE = "#7E6BA8"
GRAY = "#8D9691"

HOTSPOT_COLOR = "#FF6A00"   
HOTSPOT_HALO = True         
MAP_STYLE = "open-street-map"

ALL_REGION = "Semua (12 Wilayah)"
ALL_CATEGORY = "Semua Kategori"

NO_NEIGHBOR_REGIONS = {"KEPULAUANMERANTI"}

COLORS = {
    "HH": RED,
    "LL": BLUE,
    "HL": ORANGE,
    "LH": PURPLE,
    "NN": "#5B5B5B",
    "LAINNYA": "#B8C2BA"
}

LABELS = {
    "HH": "High-High",
    "LL": "Low-Low",
    "HL": "High-Low",
    "LH": "Low-High",
    "NN": "Tanpa Tetangga",
    "LAINNYA": "Tidak Diketahui"
}

BULAN = {
    1: "Januari", 2: "Februari", 3: "Maret", 4: "April",
    5: "Mei", 6: "Juni", 7: "Juli", 8: "Agustus",
    9: "September", 10: "Oktober", 11: "November", 12: "Desember"
}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

html, body, [class*="css"] {{
    font-family: 'DM Sans', sans-serif;
    color: {TEXT};
}}

.stApp {{
    background: {BG};
}}

.block-container {{
    max-width: 1500px;
    padding-top: 1.1rem;
    padding-bottom: 3rem;
}}

[data-testid="stMetric"] {{
    background: white;
    border: 1px solid {BORDER};
    padding: 13px 15px;
    border-radius: 12px;
}}

[data-testid="stMetricLabel"] p {{
    color: {BLACK};
    font-size: .8rem;
}}

[data-testid="stMetricValue"] {{
    color: {GREEN};
    font-weight: 700;
}}

/* Semua teks yang tadinya abu-abu menjadi hitam */
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] * {{
    color: {BLACK} !important;
}}

[data-testid="stWidgetLabel"] p,
[data-testid="stRadio"] label p {{
    color: {BLACK} !important;
}}

.hero {{
    background: linear-gradient(115deg, {GREEN}, {GREEN2});
    padding: 24px 27px;
    border-radius: 16px;
    color: white;
    margin-bottom: 14px;
}}

.hero h1 {{
    color: white;
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    margin: 7px 0;
}}

.hero p {{
    color: #E1EBE2;
    margin: 0;
}}

.section-title {{
    color: {GREEN};
    font-family: 'Playfair Display', serif;
    font-size: 1.4rem;
    font-weight: 700;
    margin-top: 1rem;
}}

.section-sub {{
    color: {BLACK};
    font-size: .88rem;
    margin-bottom: .8rem;
}}

.panel-card {{
    background: white;
    border: 1px solid {BORDER};
    border-radius: 12px;
    padding: 15px;
    color: {BLACK};
}}

.pill {{
    display: inline-block;
    background: {PALE};
    color: {GREEN};
    padding: 5px 11px;
    border-radius: 20px;
    font-size: .75rem;
    font-weight: 700;
    margin-right: 5px;
}}
</style>
""", unsafe_allow_html=True)


# =============================================================================
# PENCARIAN FILE OTOMATIS
# =============================================================================

APP_DIR = Path(__file__).resolve().parent

SEARCH_DIRS = [
    APP_DIR,
    APP_DIR.parent,
    APP_DIR / "HASIL NNA",
    APP_DIR / "HASIL MORANS",
    APP_DIR / "SHAPEFILE",
    APP_DIR.parent / "HASIL NNA",
    APP_DIR.parent / "HASIL MORANS",
    APP_DIR.parent / "SHAPEFILE"
]


def find_file(filename):
    for folder in SEARCH_DIRS:
        path = folder / filename
        if path.exists():
            return path

    for folder in [APP_DIR, APP_DIR.parent]:
        try:
            results = list(folder.rglob(filename))
            if results:
                return results[0]
        except Exception:
            pass

    return None


PATH_HOTSPOT = (
    find_file("Hotspot fix nna.csv")
    or find_file("Hotspot fix nna(1).csv")
)

PATH_NNA = (
    find_file("Hasil_NNA_Kabupaten_Revisi.csv")
    or find_file("Hasil_NNA_Kabupaten.csv")
)

PATH_GLOBAL = (
    find_file("03_Hasil_Global_Morans_I.csv")
    or find_file("Hasil_Global_Morans_I.csv")
)

PATH_LISA = (
    find_file("04_Hasil_Local_Morans_LISA.csv")
    or find_file("04_Hasil_Local_Morans_LISA_Final.csv")
    or find_file("04_Hasil_Local_Morans_LISA_english.csv")
)

PATH_DAILY = find_file("data morans.csv")
PATH_SHP = find_file("gadm41_IDN_2.shp")


# =============================================================================
# FUNGSI DATA
# =============================================================================

@st.cache_data(show_spinner=False)
def read_csv_flex(path):
    """
    Membaca CSV dengan deteksi encoding dan pemisah otomatis.
    Dicoba dua mode kutip (normal dan tanpa kutip), lalu dipilih hasil
    dengan baris terbanyak. Ini mencegah banyak baris hilang akibat
    karakter kutip nyasar (misalnya koordinat DMS 2°00'05").
    """
    if path is None:
        return None

    try:
        raw = Path(path).read_bytes()
    except Exception:
        return None

    text = None
    for encoding in ["utf-8-sig", "cp1252", "latin1"]:
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        return None

    first_line = text.splitlines()[0] if text.splitlines() else ""
    counts = {s: first_line.count(s) for s in [",", ";", "\t"]}
    separators = [
        s for s in sorted(counts, key=counts.get, reverse=True)
        if counts[s] > 0
    ]

    best = None

    for separator in separators:
        for quoting in (csv.QUOTE_MINIMAL, csv.QUOTE_NONE):
            try:
                df = pd.read_csv(
                    io.StringIO(text),
                    sep=separator,
                    quoting=quoting,
                    on_bad_lines="skip",
                    low_memory=False
                )
            except Exception:
                continue

            if df.shape[1] > 1 and not df.empty:
                if best is None or len(df) > len(best):
                    best = df

        if best is not None:
            break

    if best is None:
        try:
            best = pd.read_csv(
                io.StringIO(text),
                sep=None,
                engine="python",
                on_bad_lines="skip"
            )
        except Exception:
            return None

    best.columns = [
        str(c).strip().strip('"').replace("\ufeff", "")
        for c in best.columns
    ]

    return best


def find_col(df, candidates):
    if df is None or df.empty:
        return None

    mapping = {
        re.sub(r"[^a-z0-9]", "", str(c).lower()): c
        for c in df.columns
    }

    for candidate in candidates:
        key = re.sub(r"[^a-z0-9]", "", candidate.lower())

        if key in mapping:
            return mapping[key]

    for candidate in candidates:
        key = re.sub(r"[^a-z0-9]", "", candidate.lower())

        for normalized, original in mapping.items():
            if len(key) >= 3 and (
                key in normalized or normalized in key
            ):
                return original

    return None


def clean_region(value):
    if pd.isna(value):
        return ""

    s = str(value).strip().upper()

    s = re.sub(
        r"^(KABUPATEN|KABUPATEN ADMINISTRASI|KOTA ADMINISTRASI|KOTA|KAB\.?)\s*",
        "",
        s
    )

    s = re.sub(r"[^A-Z0-9]", "", s)

    aliases = {
        "PEKANBARU": "PEKANBARU",
        "DUMAI": "DUMAI",
        "KEPULAUANMERANTI": "KEPULAUANMERANTI",
        "MERANTI": "KEPULAUANMERANTI",
        "KUANTANSINGINGI": "KUANTANSINGINGI",
        "KUANSING": "KUANTANSINGINGI",
        "ROKANHULU": "ROKANHULU",
        "ROKANHILIR": "ROKANHILIR",
        "INDRAGIRIHULU": "INDRAGIRIHULU",
        "INDRAGIRIHILIR": "INDRAGIRIHILIR"
    }

    return aliases.get(s, s)


def to_float(value):
    if pd.isna(value):
        return np.nan

    s = str(value).strip().replace(",", ".")

    if s.lower() in ["", "nan", "none", "null", "-"]:
        return np.nan

    try:
        return float(s)
    except Exception:
        return np.nan


def parse_coord_value(raw, kind="lat"):
    """
    Mendukung:
    1. Decimal: -0.1234 atau 101.1234 (juga koma desimal)
    2. Decimal dengan titik ribuan nyasar: 101.123.456
    3. Angka bulat tanpa titik: 1011234567
    4. DMS: 2°00'05"
    5. DMS dengan tanda hubung: 200-05 atau 101-20-05 (boleh diawali minus)
    6. DMS dengan spasi
    """

    if pd.isna(raw):
        return np.nan

    txt = str(raw).strip().upper()

    if txt in ["", "NAN", "NONE", "NULL", "NAT", "-"]:
        return np.nan

    txt = txt.replace(",", ".")

    min_val, max_val = (
        (-3.5, 4.0)
        if kind == "lat"
        else (99.0, 106.0)
    )

    # 1. Koordinat desimal
    try:
        value = float(txt)

        if min_val <= value <= max_val:
            return value
    except Exception:
        pass

    # 2. Desimal rusak: banyak titik / angka bulat panjang
    compact = txt.replace(" ", "")

    if re.fullmatch(r"-?\d+(\.\d+){2,}", compact) or re.fullmatch(r"-?\d{5,}", compact):
        negative = compact.startswith("-")
        digits = re.sub(r"[^0-9]", "", compact)
        int_len = 1 if kind == "lat" else 3

        if len(digits) > int_len:
            value = float(digits[:int_len] + "." + digits[int_len:])
            value = -value if negative else value

            if min_val <= value <= max_val:
                return value

    # 3. Arah koordinat dan tanda negatif
    sign = 1

    if any(x in txt for x in ["S", "W"]):
        sign = -1

    if txt.startswith("-"):
        sign = -1

    txt = re.sub(r"[NSEW]", "", txt).strip()

    # 4. DMS dengan simbol
    match = re.search(
        r"(-?\d+(?:\.\d+)?)\s*[°º]\s*"
        r"(\d+(?:\.\d+)?)?\s*['′]?\s*"
        r"(\d+(?:\.\d+)?)?\s*[\"″]?",
        txt
    )

    if match:
        deg = float(match.group(1))
        minute = float(match.group(2) or 0)
        second = float(match.group(3) or 0)

        if 0 <= minute < 60 and 0 <= second < 60:
            sign = -1 if deg < 0 else sign
            value = sign * (
                abs(deg) + minute / 60 + second / 3600
            )

            if min_val <= value <= max_val:
                return value

    parts = re.split(r"[-\s]+", txt.strip("- "))

    if len(parts) in [2, 3] and all(x.isdigit() for x in parts):
        first = parts[0]

        if kind == "lat":
            degree_digits = 1
        else:
            degree_digits = 3

        if len(first) >= degree_digits + 2:
            deg = int(first[:degree_digits])
            minute = int(first[degree_digits:degree_digits + 2])
            second = float(first[degree_digits + 2:] or 0)

            if len(parts) >= 2:
                second = float(parts[1])

            if len(parts) == 3:
                second = float(parts[2])

        elif len(parts) == 3:
            deg = int(parts[0])
            minute = int(parts[1])
            second = float(parts[2])

        else:
            return np.nan

        if 0 <= minute < 60 and 0 <= second < 60:
            value = sign * (
                deg + minute / 60 + second / 3600
            )

            if min_val <= value <= max_val:
                return value

    return np.nan


def parse_coord(series, kind):
    return series.apply(
        lambda x: parse_coord_value(x, kind)
    )


def fmt(value, decimal=2):
    if pd.isna(value):
        return "—"

    try:
        return f"{float(value):,.{decimal}f}".replace(
            ",", "X"
        ).replace(".", ",").replace("X", ".")
    except Exception:
        return "—"


def lisa_code(value):
    s = str(value).upper()
    compact = re.sub(r"[^A-Z]", "", s)

    no_neighbor_tokens = [
        "TANPA",
        "TIDAKADATETANGGA",
        "TIDAKMEMILIKITETANGGA",
        "TIDAKPUNYATETANGGA",
        "NONEIGHBOR",
        "NONEIGHBOUR",
        "NOLINK",
        "ISOLAT"
    ]

    if any(t in compact for t in no_neighbor_tokens) or re.search(r"\bNN\b", s):
        return "NN"

    if "HIGH-HIGH" in s or re.search(r"\bHH\b", s):
        return "HH"

    if "LOW-LOW" in s or re.search(r"\bLL\b", s):
        return "LL"

    if "HIGH-LOW" in s or re.search(r"\bHL\b", s):
        return "HL"

    if "LOW-HIGH" in s or re.search(r"\bLH\b", s):
        return "LH"

    return "LAINNYA"


def hex_to_rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def style_fig(fig):
    """Semua teks grafik (judul, sumbu, legenda) berwarna hitam."""
    fig.update_layout(
        font=dict(color=BLACK),
        title_font=dict(color=BLACK),
        legend=dict(font=dict(color=BLACK))
    )
    fig.update_xaxes(
        tickfont=dict(color=BLACK),
        title_font=dict(color=BLACK)
    )
    fig.update_yaxes(
        tickfont=dict(color=BLACK),
        title_font=dict(color=BLACK)
    )
    return fig

COLUMN_LABELS = {
    "kabupaten": "Kabupaten/Kota",
    "kabkota": "Kabupaten/Kota",
    "name2": "Kabupaten/Kota",
    "wilayah": "Kabupaten/Kota",
    "namawilayah": "Kabupaten/Kota",

    "hotspotawal": "Jumlah Hotspot Awal",
    "jumlahhotspot": "Jumlah Hotspot Dianalisis",
    "totalhotspot": "Jumlah Hotspot Dianalisis",

    "robsm": "Jarak Terdekat Teramati (meter)",
    "rexpm": "Jarak Terdekat Jika Acak (meter)",
    "robs": "Jarak Terdekat Teramati",
    "rexp": "Jarak Terdekat Jika Acak",
    "nnrrratio": "Nearest Neighbor Ratio",
    "nnrratio": "Nearest Neighbor Ratio",
    "nnr": "Nearest Neighbor Ratio",
    "nni": "Nearest Neighbor Ratio",
    "rasionnr": "Nearest Neighbor Ratio",
    "pola": "Pola Sebaran Titik",
    "pattern": "Pola Sebaran Titik",
    "keterangan": "Keterangan",

    "zscore": "Nilai Z",
    "pvalue": "Nilai P (P-Value)",
    "psim": "Nilai P (P-Value)",

    "localmoranii": "Nilai Local Moran's I",
    "localmoransi": "Nilai Local Moran's I",
    "moranii": "Nilai Local Moran's I",
    "ii": "Nilai Local Moran's I",
    "eii": "Nilai Harapan Local Moran's I",
    "varii": "Ragam Local Moran's I",
    "kategorilisa": "Kategori LISA",
    "kategori": "Kategori LISA",
    "quadrant": "Kuadran",
    "kuadran": "Kuadran",
    "cluster": "Klaster",
    "klaster": "Klaster",
    "neighbors": "Tetangga",
    "tetangga": "Tetangga",
    "jumlahtetangga": "Jumlah Tetangga",
    "nneighbors": "Jumlah Tetangga",

    "morani": "Nilai Global Moran's I",
    "expectedi": "Nilai Harapan Moran's I",
    "variancei": "Ragam Moran's I",
    "alpha": "Taraf Signifikansi (Alpha)",
    "interpretasi": "Kesimpulan"
}


def friendly_label(col):
    key = re.sub(r"[^a-z0-9]", "", str(col).lower())

    if key in COLUMN_LABELS:
        return COLUMN_LABELS[key]

    text = re.sub(r"_+", " ", str(col)).strip()

    return " ".join(
        w if (w.isupper() and len(w) <= 4) else w.capitalize()
        for w in text.split()
    )


def friendly_df(df):
    """Salinan tabel dengan nama kolom yang mudah dipahami (tanpa garis bawah)."""
    out = df.copy()
    names, used = [], {}

    for c in out.columns:
        label = friendly_label(c)

        if label in used:
            used[label] += 1
            label = f"{label} ({used[label]})"
        else:
            used[label] = 1

        names.append(label)

    out.columns = names
    return out


# =============================================================================
# MEMUAT DATA
# =============================================================================

df_hs = read_csv_flex(PATH_HOTSPOT)
df_nna = read_csv_flex(PATH_NNA)
df_global = read_csv_flex(PATH_GLOBAL)
df_lisa = read_csv_flex(PATH_LISA)
df_daily = read_csv_flex(PATH_DAILY)

gdf = None

if PATH_SHP is not None and gpd is not None:
    try:
        gdf = gpd.read_file(PATH_SHP)

        if "NAME_1" in gdf.columns:
            mask = gdf["NAME_1"].astype(str).str.upper() == "RIAU"
            if mask.any():
                gdf = gdf[mask].copy()

        col_name = find_col(
            gdf,
            ["NAME_2", "Kabupaten", "Kab_Kota", "Wilayah"]
        )

        if col_name is None:
            st.error("Kolom nama kabupaten tidak ditemukan pada shapefile.")
            gdf = None
        else:
            gdf["wilayah"] = gdf[col_name].apply(clean_region)

            if gdf.crs is None:
                st.error("CRS shapefile tidak diketahui.")
                gdf = None
            else:
                gdf = gdf.to_crs(epsg=4326)

                centroids = gdf.to_crs(epsg=3857).geometry.centroid
                centroids = gpd.GeoSeries(
                    centroids,
                    crs=3857
                ).to_crs(epsg=4326)

                gdf["lon_c"] = centroids.x
                gdf["lat_c"] = centroids.y

    except Exception as e:
        st.error(f"Gagal membaca shapefile: {e}")
        gdf = None


# =============================================================================
# MEMBACA NNA DAN LISA PER WILAYAH
# =============================================================================

regions = {}

if gdf is not None:
    for _, row in gdf.iterrows():
        w = row["wilayah"]

        regions[w] = {
            "wilayah": w,
            "jumlah_hotspot": np.nan,
            "nnr": np.nan,
            "pola_nna": "—",
            "z_nna": np.nan,
            "moran_ii": np.nan,
            "z_lisa": np.nan,
            "p_lisa": np.nan,
            "kategori_lisa": "Tidak Diketahui",
            "kode_lisa": "LAINNYA",
            "punya_tetangga": True,
            "status_tetangga": "Memiliki Tetangga",
            "lat": row["lat_c"],
            "lon": row["lon_c"]
        }


def ensure_region(w):
    if not w:
        return

    if w not in regions:
        regions[w] = {
            "wilayah": w,
            "jumlah_hotspot": np.nan,
            "nnr": np.nan,
            "pola_nna": "—",
            "z_nna": np.nan,
            "moran_ii": np.nan,
            "z_lisa": np.nan,
            "p_lisa": np.nan,
            "kategori_lisa": "Tidak Diketahui",
            "kode_lisa": "LAINNYA",
            "punya_tetangga": True,
            "status_tetangga": "Memiliki Tetangga",
            "lat": np.nan,
            "lon": np.nan
        }


# NNA
col_nna_region = find_col(
    df_nna,
    ["Kabupaten", "Kab_Kota", "NAME_2", "Wilayah", "Nama_Wilayah"]
)

col_nna_count = find_col(
    df_nna,
    ["Jumlah_Hotspot", "Total_Hotspot", "Hotspot", "Jumlah"]
)

col_nna_ratio = find_col(
    df_nna,
    ["NNR_R_Ratio", "NNR", "NNI", "Rasio_NNR"]
)

col_nna_pattern = find_col(
    df_nna,
    ["Pola", "Pattern", "Keterangan"]
)

col_nna_z = find_col(
    df_nna,
    ["Z_Score", "ZScore", "Z"]
)

if df_nna is not None and col_nna_region:
    for _, row in df_nna.iterrows():
        w = clean_region(row[col_nna_region])
        if not w:
            continue

        ensure_region(w)

        if col_nna_count:
            regions[w]["jumlah_hotspot"] = to_float(
                row[col_nna_count]
            )

        if col_nna_ratio:
            regions[w]["nnr"] = to_float(
                row[col_nna_ratio]
            )

        if col_nna_pattern:
            regions[w]["pola_nna"] = str(
                row[col_nna_pattern]
            )

        if col_nna_z:
            regions[w]["z_nna"] = to_float(
                row[col_nna_z]
            )


# LISA
col_lisa_region = find_col(
    df_lisa,
    ["Kabupaten", "Kab_Kota", "NAME_2", "Wilayah", "Nama_Wilayah"]
)

col_ii = find_col(
    df_lisa,
    ["Local_Moran_Ii", "Moran_Ii", "Ii", "Local_Morans_I"]
)

col_z = find_col(
    df_lisa,
    ["Z_Score", "ZScore", "Z"]
)

col_p = find_col(
    df_lisa,
    ["P_Value", "PValue", "P_Sim", "P"]
)

col_category = find_col(
    df_lisa,
    ["Kategori_LISA", "Quadrant", "Kuadran", "Cluster", "Klaster", "Kategori"]
)

col_neighbors = find_col(
    df_lisa,
    ["Neighbors", "Tetangga", "N_Neighbors", "Jumlah_Tetangga"]
)

col_lisa_count = find_col(
    df_lisa,
    ["Jumlah_Hotspot", "Total_Hotspot", "Hotspot"]
)

NO_NEIGHBOR_TEXT = [
    "", "-", "0", "[]", "none", "nan", "null", "tidak ada",
    "tidak memiliki", "tanpa", "no neighbors", "no neighbours",
    "no neighbor", "no neighbour"
]

if df_lisa is not None and col_lisa_region:
    for _, row in df_lisa.iterrows():
        w = clean_region(row[col_lisa_region])
        if not w:
            continue

        ensure_region(w)

        ii = to_float(row[col_ii]) if col_ii else np.nan
        z = to_float(row[col_z]) if col_z else np.nan
        p = to_float(row[col_p]) if col_p else np.nan

        category = (
            str(row[col_category])
            if col_category and pd.notna(row[col_category])
            else "Tidak Diketahui"
        )

        code = lisa_code(category)

        # Deteksi wilayah tanpa tetangga :
        no_neighbor = (code == "NN")

        # a) Dari kolom tetangga
        if col_neighbors:
            raw_nb = row[col_neighbors]

            if pd.isna(raw_nb) or str(raw_nb).strip().lower() in NO_NEIGHBOR_TEXT:
                no_neighbor = True
            else:
                nb = to_float(raw_nb)
                if pd.notna(nb) and nb <= 0:
                    no_neighbor = True

        # b) Local Moran's I = 0 dan z kosong/0 (ciri khas tanpa tetangga)
        if pd.notna(ii) and ii == 0 and (pd.isna(z) or z == 0):
            no_neighbor = True

        # c) Daftar manual
        if w in NO_NEIGHBOR_REGIONS:
            no_neighbor = True

        if no_neighbor:
            code = "NN"
            category = "Tanpa Tetangga"

        regions[w]["moran_ii"] = ii
        regions[w]["z_lisa"] = z
        regions[w]["p_lisa"] = p
        regions[w]["kategori_lisa"] = category
        regions[w]["kode_lisa"] = code
        regions[w]["punya_tetangga"] = not no_neighbor
        regions[w]["status_tetangga"] = (
            "Tidak Memiliki Tetangga"
            if no_neighbor
            else "Memiliki Tetangga"
        )

        if col_lisa_count and pd.isna(
            regions[w]["jumlah_hotspot"]
        ):
            regions[w]["jumlah_hotspot"] = to_float(
                row[col_lisa_count]
            )

for _w in NO_NEIGHBOR_REGIONS:
    if _w in regions:
        regions[_w]["kode_lisa"] = "NN"
        regions[_w]["kategori_lisa"] = "Tanpa Tetangga"
        regions[_w]["punya_tetangga"] = False
        regions[_w]["status_tetangga"] = "Tidak Memiliki Tetangga"


df_master = pd.DataFrame(list(regions.values()))

if not df_master.empty:
    df_master = df_master.drop_duplicates(
        subset=["wilayah"]
    ).sort_values("wilayah").reset_index(drop=True)

nama_tampil = {}
if gdf is not None:
    nama_tampil = dict(zip(gdf["wilayah"], gdf[col_name]))


# =============================================================================
# DATA HOTSPOT DAN PENCOCOKAN WILAYAH
# =============================================================================

hs_work = pd.DataFrame()
col_date_hs = None
valid_coord_count = 0
n_coord_fail = 0
fail_samples = pd.DataFrame()
n_unmatched = 0

if df_hs is not None and not df_hs.empty:

    col_lat = find_col(
        df_hs,
        ["latitude", "lat", "y", "LATITUDE"]
    )

    col_lon = find_col(
        df_hs,
        ["longitude", "lon", "lng", "x", "LONGITUDE"]
    )

    col_hs_region = find_col(
        df_hs,
        ["NAME_2", "Kabupaten", "Kab_Kota", "Wilayah", "Nama_Wilayah"]
    )

    col_date_hs = find_col(
        df_hs,
        ["acq_date", "tanggal", "date"]
    )

    if col_lat and col_lon:

        hs_work = df_hs.copy()

        hs_work["lat_use"] = parse_coord(
            hs_work[col_lat], "lat"
        )

        hs_work["lon_use"] = parse_coord(
            hs_work[col_lon], "lon"
        )

        failed_mask = hs_work["lat_use"].isna() | hs_work["lon_use"].isna()
        n_coord_fail = int(failed_mask.sum())

        if n_coord_fail:
            fail_samples = hs_work.loc[
                failed_mask, [col_lat, col_lon]
            ].head(10)

        hs_work = hs_work.dropna(
            subset=["lat_use", "lon_use"]
        ).copy()

        hs_work = hs_work[
            hs_work["lat_use"].between(-3.5, 4.0)
            & hs_work["lon_use"].between(99.0, 106.0)
        ].copy()

        valid_coord_count = len(hs_work)

        valid_list = (
            df_master["wilayah"].tolist()
            if not df_master.empty
            else []
        )

        # Cocokkan nama kabupaten dari CSV
        if col_hs_region:
            hs_work["wilayah"] = hs_work[
                col_hs_region
            ].apply(clean_region)
        else:
            hs_work["wilayah"] = ""

        if gdf is not None and not gdf.empty:
            polygons = gdf[["wilayah", "geometry"]].copy()

            unknown = ~hs_work["wilayah"].isin(valid_list)

            # (a) titik berada DI DALAM poligon
            if unknown.any():
                try:
                    pts = gpd.GeoDataFrame(
                        hs_work.loc[unknown, ["lat_use", "lon_use"]].copy(),
                        geometry=gpd.points_from_xy(
                            hs_work.loc[unknown, "lon_use"],
                            hs_work.loc[unknown, "lat_use"]
                        ),
                        crs="EPSG:4326"
                    )

                    joined = gpd.sjoin(
                        pts,
                        polygons,
                        how="left",
                        predicate="within"
                    )
                    joined = joined[~joined.index.duplicated(keep="first")]

                    hs_work.loc[pts.index, "wilayah"] = (
                        joined["wilayah"].reindex(pts.index).values
                    )

                except Exception as e:
                    st.warning(
                        f"Pencocokan wilayah berdasarkan posisi gagal: {e}"
                    )

            # (b) titik di pesisir/pulau kecil: ambil poligon terdekat (<= 5 km)
            unknown = ~hs_work["wilayah"].isin(valid_list)

            if unknown.any():
                try:
                    pts2 = gpd.GeoDataFrame(
                        hs_work.loc[unknown, ["lat_use", "lon_use"]].copy(),
                        geometry=gpd.points_from_xy(
                            hs_work.loc[unknown, "lon_use"],
                            hs_work.loc[unknown, "lat_use"]
                        ),
                        crs="EPSG:4326"
                    ).to_crs(epsg=3857)

                    near = gpd.sjoin_nearest(
                        pts2,
                        polygons.to_crs(epsg=3857),
                        how="left",
                        max_distance=5000
                    )
                    near = near[~near.index.duplicated(keep="first")]

                    hs_work.loc[pts2.index, "wilayah"] = (
                        near["wilayah"].reindex(pts2.index).values
                    )

                except Exception:
                    pass

        n_unmatched = int((~hs_work["wilayah"].isin(valid_list)).sum())

        hs_work = hs_work[
            hs_work["wilayah"].isin(valid_list)
        ].copy()

        if not df_master.empty:
            hs_work = hs_work.merge(
                df_master[
                    [
                        "wilayah",
                        "kategori_lisa",
                        "kode_lisa",
                        "status_tetangga"
                    ]
                ],
                on="wilayah",
                how="left"
            )


# =============================================================================
# STATE FILTER
# =============================================================================

if "wilayah_terpilih" not in st.session_state:
    st.session_state["wilayah_terpilih"] = ALL_REGION

if "kategori_lisa_filter" not in st.session_state:
    st.session_state["kategori_lisa_filter"] = ALL_CATEGORY


def on_region_change():
    w = st.session_state["wilayah_terpilih"]

    if w != ALL_REGION and not df_master.empty:
        row = df_master[df_master["wilayah"] == w]

        if not row.empty:
            code = row.iloc[0]["kode_lisa"]

            if code in ["HH", "LL", "HL", "LH", "NN"]:
                st.session_state["kategori_lisa_filter"] = code
            else:
                st.session_state["kategori_lisa_filter"] = ALL_CATEGORY


def on_category_change():
    category = st.session_state["kategori_lisa_filter"]

    if category != ALL_CATEGORY:
        selected = st.session_state["wilayah_terpilih"]

        if selected != ALL_REGION:
            row = df_master[
                df_master["wilayah"] == selected
            ]

            if row.empty or row.iloc[0]["kode_lisa"] != category:
                st.session_state["wilayah_terpilih"] = ALL_REGION


def reset_filter():
    st.session_state["wilayah_terpilih"] = ALL_REGION
    st.session_state["kategori_lisa_filter"] = ALL_CATEGORY


# =============================================================================
# HEADER
# =============================================================================

st.markdown("""
<div class="hero">
    <div style="color:#C7DCCB;letter-spacing:2px;font-size:12px;font-weight:700;">
        DASHBOARD INTERAKTIF · PROVINSI RIAU (2021-2025)
    </div>
    <h1>Analisis Kebakaran Hutan dan Lahan</h1>
    <p>
        Peta Hotspot, Klaster LISA, Nearest Neighbor Analysis
        dan Local Moran's I
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<span class="pill">2021–2025</span>'
    '<span class="pill">12 Kabupaten/Kota</span>'
    '<span class="pill">Hotspot · NNA · LISA</span>',
    unsafe_allow_html=True
)

tab1, tab2 = st.tabs([
    "Halaman 1 · Analisis Spasial",
    "Halaman 2 · Random Forest"
])


# =============================================================================
# HALAMAN 1
# =============================================================================

with tab1:

    # =========================================================================
    # TANGKAP KLIK PADA PETA (dibaca dari render sebelumnya)
    # =========================================================================
    if "map_ver" not in st.session_state:
        st.session_state["map_ver"] = 0

    _chart_key = f"peta_riau_{st.session_state['map_ver']}"
    _valid_regions = (
        set(df_master["wilayah"].tolist()) if not df_master.empty else set()
    )

    try:
        _state = st.session_state.get(_chart_key)
        _clicked_pts = list(_state["selection"]["points"]) if _state else []
    except Exception:
        _clicked_pts = []

    if _clicked_pts:
        _pt = _clicked_pts[0]
        _w = None

        _cd = _pt.get("customdata")
        if isinstance(_cd, (list, tuple)) and len(_cd) > 0:
            _cd = _cd[0]
        if isinstance(_cd, str) and _cd in _valid_regions:
            _w = _cd

        if _w is None and _pt.get("location") in _valid_regions:
            _w = _pt.get("location")

        if _w is None:
            _lst = st.session_state.get("trace_regions", {}).get(
                _pt.get("curve_number")
            )
            _idx = _pt.get("point_index", _pt.get("point_number"))
            if _lst is not None and _idx is not None and int(_idx) < len(_lst):
                _w = _lst[int(_idx)]

        if _w in _valid_regions:
            if st.session_state["wilayah_terpilih"] == _w:
                reset_filter()  
            else:
                st.session_state["wilayah_terpilih"] = _w
                _code = df_master.loc[
                    df_master["wilayah"] == _w, "kode_lisa"
                ].iloc[0]
                st.session_state["kategori_lisa_filter"] = (
                    _code if _code in ["HH", "LL", "HL", "LH", "NN"]
                    else ALL_CATEGORY
                )

        st.session_state["map_ver"] += 1
        _chart_key = f"peta_riau_{st.session_state['map_ver']}"

    if not df_master.empty:
        region_options = (
            [ALL_REGION] + df_master["wilayah"].tolist()
        )
    else:
        region_options = [ALL_REGION]

    if st.session_state["wilayah_terpilih"] not in region_options:
        st.session_state["wilayah_terpilih"] = ALL_REGION

    selected_region = st.session_state["wilayah_terpilih"]
    selected_category = st.session_state["kategori_lisa_filter"]

    # Filter data wilayah
    if selected_category != ALL_CATEGORY:
        df_filtered = df_master[
            df_master["kode_lisa"] == selected_category
        ].copy()
    else:
        df_filtered = df_master.copy()

    if (
        selected_region != ALL_REGION
        and selected_region not in df_filtered["wilayah"].tolist()
    ):
        selected_region = ALL_REGION
        st.session_state["wilayah_terpilih"] = ALL_REGION

    # =========================================================================
    # KPI
    # =========================================================================

    if selected_region != ALL_REGION:
        rw = df_master[
            df_master["wilayah"] == selected_region
        ].iloc[0]

        k1 = fmt(rw["jumlah_hotspot"], 0)
        k2 = rw["kode_lisa"]
        k3 = fmt(rw["nnr"], 4)
        k4 = fmt(rw["moran_ii"], 4)

        l1 = f"Hotspot · {nama_tampil.get(selected_region, selected_region)}"
        l2 = "Kategori LISA"
        l3 = "Nearest Neighbor Ratio"
        l4 = "Local Moran's I"

    else:
        total_hotspot = (
            len(df_hs)
            if df_hs is not None and not df_hs.empty
            else df_master["jumlah_hotspot"].sum(min_count=1)
        )

        k1 = fmt(total_hotspot, 0)
        k2 = (
            f"{(df_master['kode_lisa'] == 'HH').sum()} HH · "
            f"{(df_master['kode_lisa'] == 'LL').sum()} LL"
        )
        k3 = fmt(df_master["nnr"].mean(), 4)
        k4 = str(
            int((~df_master["punya_tetangga"].astype(bool)).sum())
        )

        l1 = "Total Titik Hotspot"
        l2 = "Klaster Utama LISA"
        l3 = "Rata-rata Nearest Neighbor Ratio"
        l4 = "Wilayah Tanpa Tetangga"

    a, b, c, d = st.columns(4)

    a.metric(l1, k1)
    b.metric(l2, k2)
    c.metric(l3, k3)
    d.metric(l4, k4)

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Peta Interaktif Terpadu</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-sub">'
        'Klik poligon kabupaten/kota untuk memilih wilayah. '
        'Seluruh titik hotspot pada wilayah terpilih akan ditampilkan. '
        'Warna poligon menunjukkan kategori LISA.'
        '</div>',
        unsafe_allow_html=True
    )

    map_col, control_col = st.columns([2.2, 1.05])

    # =========================================================================
    # PETA
    # =========================================================================

    with map_col:

        if gdf is None or gdf.empty:

            st.error(
                "Shapefile Riau tidak ditemukan atau gagal dibaca. "
                "Pastikan gadm41_IDN_2.shp beserta file pendukungnya tersedia."
            )

        else:

            p_gdf = gdf.merge(
                df_master,
                on="wilayah",
                how="left",
                suffixes=("", "_data")
            )

            p_gdf["kode_lisa"] = p_gdf["kode_lisa"].fillna("LAINNYA")
            p_gdf["kategori_lisa"] = p_gdf["kategori_lisa"].fillna("Tidak Diketahui")
            p_gdf["status_tetangga"] = p_gdf["status_tetangga"].fillna("Memiliki Tetangga")
            p_gdf["jumlah_hotspot"] = pd.to_numeric(
                p_gdf["jumlah_hotspot"], errors="coerce"
            ).fillna(0)
            p_gdf["nama"] = p_gdf["wilayah"].map(nama_tampil).fillna(p_gdf["wilayah"])

            # titik label di DALAM poligon 
            rep = p_gdf.geometry.representative_point()
            p_gdf["lat_c"] = rep.y
            p_gdf["lon_c"] = rep.x

            geo_df = p_gdf[["wilayah", "geometry"]].copy()
            geo_df["geometry"] = geo_df.geometry.simplify(
                0.002, preserve_topology=True
            )
            geojson = json.loads(geo_df.to_json())

            def hover_wilayah(row):
                return (
                    f"<b>{row['nama']}</b><br>"
                    f"Kategori: {row['kode_lisa']} · {LABELS.get(row['kode_lisa'], '')}<br>"
                    f"Klaster: {row['kategori_lisa']}<br>"
                    f"Hotspot: {fmt(row['jumlah_hotspot'], 0)}<br>"
                    f"Nearest Neighbor Ratio: {fmt(row['nnr'], 4)}<br>"
                    f"Local Moran's I: {fmt(row['moran_ii'], 4)}<br>"
                    f"Status: {row['status_tetangga']}"
                )

            hover_by_region = {
                r["wilayah"]: hover_wilayah(r) for _, r in p_gdf.iterrows()
            }

            fig = go.Figure()

            def add_region_trace(df_sub, code, opacity, line):
                if df_sub.empty:
                    return
                fig.add_trace(
                    go.Choroplethmap(
                        geojson=geojson,
                        featureidkey="properties.wilayah",
                        locations=df_sub["wilayah"].tolist(),
                        z=[1] * len(df_sub),
                        colorscale=[[0, COLORS[code]], [1, COLORS[code]]],
                        showscale=False,
                        marker=dict(opacity=opacity, line=line),
                        text=[hover_by_region[w] for w in df_sub["wilayah"]],
                        hovertemplate="%{text}<extra></extra>",
                        customdata=df_sub["wilayah"].tolist(),
                        name=f"{code} · {LABELS[code]}"
                    )
                )

            # 1) Poligon dasar (diredupkan bila ada pilihan)
            base = (
                p_gdf
                if selected_region == ALL_REGION
                else p_gdf[p_gdf["wilayah"] != selected_region]
            )

            for code in ["HH", "LL", "HL", "LH", "NN", "LAINNYA"]:
                sub = base[base["kode_lisa"] == code]

                if selected_region != ALL_REGION:
                    op = 0.18
                elif selected_category != ALL_CATEGORY:
                    op = 0.85 if code == selected_category else 0.18
                else:
                    op = 0.85

                add_region_trace(
                    sub, code, op, dict(color="#FFFFFF", width=1.3)
                )

            # 2) Wilayah terpilih menonjol 
            if selected_region != ALL_REGION:
                sel_df = p_gdf[p_gdf["wilayah"] == selected_region]
                if not sel_df.empty:
                    add_region_trace(
                        sel_df,
                        sel_df.iloc[0]["kode_lisa"],
                        1.0,
                        dict(color="#172A22", width=3.5)
                    )

            # 3) Titik hotspot 
            hotspot_view = pd.DataFrame()

            if not hs_work.empty:
                hotspot_view = hs_work

                if selected_region != ALL_REGION:
                    hotspot_view = hotspot_view[
                        hotspot_view["wilayah"] == selected_region
                    ]
                elif selected_category != ALL_CATEGORY:
                    hotspot_view = hotspot_view[
                        hotspot_view["kode_lisa"] == selected_category
                    ]

            if not hotspot_view.empty:

                tgl = (
                    hotspot_view[col_date_hs].astype(str)
                    if col_date_hs
                    else "—"
                )

                hover_hotspot = (
                    "<b>Hotspot</b><br>Wilayah: "
                    + hotspot_view["wilayah"].map(nama_tampil).fillna(hotspot_view["wilayah"])
                    + "<br>Kategori LISA: "
                    + hotspot_view["kode_lisa"].map(LABELS).fillna("Tidak Diketahui")
                    + "<br>Tanggal: "
                    + tgl
                    + "<br>Lat: "
                    + hotspot_view["lat_use"].round(5).astype(str)
                    + " | Lon: "
                    + hotspot_view["lon_use"].round(5).astype(str)
                )

                pt_size = 7 if selected_region != ALL_REGION else 5

                if HOTSPOT_HALO:
                    fig.add_trace(
                        go.Scattermap(
                            lat=hotspot_view["lat_use"].tolist(),
                            lon=hotspot_view["lon_use"].tolist(),
                            mode="markers",
                            marker=dict(
                                size=pt_size + 2,
                                color="#FFFFFF",
                                opacity=0.55
                            ),
                            hoverinfo="skip",
                            name="Halo Hotspot"
                        )
                    )

                fig.add_trace(
                    go.Scattermap(
                        lat=hotspot_view["lat_use"].tolist(),
                        lon=hotspot_view["lon_use"].tolist(),
                        mode="markers",
                        marker=dict(
                            size=pt_size,
                            color=HOTSPOT_COLOR,
                            opacity=0.8
                        ),
                        text=hover_hotspot.tolist(),
                        hovertemplate="%{text}<extra></extra>",
                        customdata=hotspot_view["wilayah"].tolist(),
                        name="Titik Hotspot"
                    )
                )

            # 4) Label wilayah (titik putih)
            lab = (
                p_gdf
                if selected_region == ALL_REGION
                else p_gdf[p_gdf["wilayah"] == selected_region]
            )

            fig.add_trace(
                go.Scattermap(
                    lat=lab["lat_c"].tolist(),
                    lon=lab["lon_c"].tolist(),
                    mode="markers+text",
                    text=lab["nama"].tolist(),
                    textposition="top center",
                    textfont=dict(size=11, color=BLACK),
                    marker=dict(size=9, color="white", opacity=0.95),
                    hovertext=[hover_by_region[w] for w in lab["wilayah"]],
                    hoverinfo="text",
                    customdata=lab["wilayah"].tolist(),
                    name="Label wilayah"
                )
            )

            st.session_state["trace_regions"] = {
                i: list(tr.customdata)
                for i, tr in enumerate(fig.data)
                if tr.customdata is not None
            }

            # 5) Pusat dan zoom ke wilayah terpilih atau seluruh Riau
            focus_geo = (
                gdf
                if selected_region == ALL_REGION
                else gdf[gdf["wilayah"] == selected_region]
            )
            minx, miny, maxx, maxy = focus_geo.total_bounds
            span = max(maxx - minx, (maxy - miny) * 1.5, 0.05)
            zoom = float(np.log2(360 / span) - 0.3)

            fig.update_layout(
                map=dict(
                    style=MAP_STYLE,
                    center=dict(
                        lat=(miny + maxy) / 2,
                        lon=(minx + maxx) / 2
                    ),
                    zoom=zoom
                ),
                height=600,
                margin=dict(l=0, r=0, t=0, b=0),
                showlegend=False,
                uirevision=f"{selected_region}|{selected_category}",
                clickmode="event+select",
                paper_bgcolor="#FFFFFF"
            )

            legend_html = ""
            for code in ["HH", "LL", "HL", "LH", "NN", "LAINNYA"]:
                n_code = int((p_gdf["kode_lisa"] == code).sum())
                if n_code:
                    fg = "#FFFFFF" if code in ["HH", "LL", "LH", "NN"] else "#1B1B1B"
                    legend_html += (
                        f'<span class="pill" style="background:{COLORS[code]};'
                        f'color:{fg}">{code} · {LABELS[code]} ({n_code})</span>'
                    )
            st.markdown(legend_html, unsafe_allow_html=True)

            st.plotly_chart(
                fig,
                key=_chart_key,
                on_select="rerun",
                selection_mode=["points"],
                use_container_width=True,
                config={"scrollZoom": True, "displaylogo": False}
            )

            st.markdown(
                f"""
<div class="panel-card">
<b>Kategori LISA</b><br>
<span style="font-size:.88rem;">
<span style="color:{COLORS['HH']};">●</span>
<b>HH (High-High)</b>: hotspot di wilayah ini tinggi dan wilayah tetangganya
juga tinggi. Kebakaran mengelompok di satu kawasan sehingga perlu perhatian utama.<br>
<span style="color:{COLORS['LL']};">●</span>
<b>LL (Low-Low)</b>: hotspot di wilayah ini rendah dan wilayah tetangganya
juga rendah. Kawasan ini relatif lebih aman.<br>
<span style="color:{COLORS['HL']};">●</span>
<b>HL (High-Low)</b>: hotspot di wilayah ini tinggi, tetapi tetangganya rendah.
Wilayah ini menonjol sendirian (pencilan).<br>
<span style="color:{COLORS['LH']};">●</span>
<b>LH (Low-High)</b>: hotspot di wilayah ini rendah, tetapi tetangganya tinggi.
Wilayah ini berpotensi terdampak dari sekitarnya.<br>
<span style="color:{COLORS['NN']};">●</span>
<b>NN (Tanpa Tetangga)</b>: wilayah tidak berbatasan dengan wilayah lain
(misalnya wilayah kepulauan), sehingga perbandingan dengan tetangga tidak dapat dihitung.<br>
</span>
</div>
""",
                unsafe_allow_html=True
            )


    # =========================================================================
    # PANEL KANAN
    # =========================================================================

    with control_col:

        st.markdown(
            '<div class="panel-card">',
            unsafe_allow_html=True
        )

        st.markdown("#### Filter & Informasi Wilayah")

        st.selectbox(
            "Wilayah Pengamatan",
            region_options,
            key="wilayah_terpilih",
            on_change=on_region_change,
            format_func=lambda w: (
                w if w == ALL_REGION else nama_tampil.get(w, w.title())
            )
        )

        st.selectbox(
            "Kategori LISA",
            [
                ALL_CATEGORY,
                "HH",
                "LL",
                "HL",
                "LH",
                "NN"
            ],
            key="kategori_lisa_filter",
            on_change=on_category_change,
            format_func=lambda c: (
                c if c == ALL_CATEGORY else f"{c} · {LABELS.get(c, c)}"
            )
        )

        st.button(
            "↺ Reset Pilihan Wilayah",
            on_click=reset_filter,
            use_container_width=True
        )

        st.markdown("---")

        # Baca state terbaru
        selected_region = st.session_state["wilayah_terpilih"]
        selected_category = st.session_state["kategori_lisa_filter"]

        if selected_region != ALL_REGION:

            rw = df_master[
                df_master["wilayah"] == selected_region
            ].iloc[0]

            st.markdown(
                f"**Wilayah:** {nama_tampil.get(selected_region, selected_region)}"
            )
            st.markdown(
                f"**Kategori LISA:** `{rw['kode_lisa']}`"
            )
            st.markdown(
                f"**Status Tetangga:** {rw['status_tetangga']}"
            )
            st.markdown(
                f"**Jumlah Hotspot:** {fmt(rw['jumlah_hotspot'], 0)}"
            )
            st.markdown(
                f"**Nearest Neighbor Ratio:** {fmt(rw['nnr'], 4)}"
            )
            st.markdown(
                f"**Local Moran's I:** {fmt(rw['moran_ii'], 4)}"
            )
            st.markdown(
                f"**P-Value:** {fmt(rw['p_lisa'], 4)}"
            )

        else:

            st.caption(
                "Menampilkan ringkasan wilayah berdasarkan filter."
            )

            st.dataframe(
                df_filtered[
                    ["wilayah", "kode_lisa", "jumlah_hotspot"]
                ].rename(columns={
                    "wilayah": "Kabupaten/Kota",
                    "kode_lisa": "Kategori LISA",
                    "jumlah_hotspot": "Jumlah Hotspot"
                }),
                use_container_width=True,
                height=480,
                hide_index=True
            )

        st.markdown("</div>", unsafe_allow_html=True)

    # =========================================================================
    # GRAFIK BAR DI BAWAH PETA 
    # =========================================================================

    selected_region = st.session_state["wilayah_terpilih"]
    selected_category = st.session_state["kategori_lisa_filter"]

    filter_active = (
        selected_region != ALL_REGION
        or selected_category != ALL_CATEGORY
    )

    def highlight_flags(df_sub):
        if selected_region != ALL_REGION:
            return (df_sub["wilayah"] == selected_region).tolist()
        if selected_category != ALL_CATEGORY:
            return (df_sub["kode_lisa"] == selected_category).tolist()
        return [True] * len(df_sub)

    def make_bar(df_src, value_col, color_fn, axis_title, hover_label, decimals):
        d_ = df_src.dropna(subset=[value_col]).sort_values(
            value_col
        ).reset_index(drop=True)

        if d_.empty:
            return None

        flags = highlight_flags(d_)
        names = [nama_tampil.get(w, w.title()) for w in d_["wilayah"]]
        vals = d_[value_col].astype(float).tolist()

        colors, line_colors, line_widths = [], [], []
        text_colors, tick_text = [], []

        for i, (w, ok) in enumerate(zip(d_["wilayah"], flags)):
            base_color = color_fn(d_.iloc[i])
            is_selected = (
                selected_region != ALL_REGION and w == selected_region
            )

            colors.append(
                hex_to_rgba(base_color, 1.0 if ok else 0.22)
            )
            line_colors.append("#172A22" if is_selected else "rgba(0,0,0,0)")
            line_widths.append(2.5 if is_selected else 0)
            text_colors.append(BLACK)
            tick_text.append(
                f"<b>{names[i]}</b>" if (filter_active and ok) else names[i]
            )

        lo = min(vals + [0.0])
        hi = max(vals + [0.0])
        span_v = (hi - lo) or 1.0
        pad = span_v * 0.28
        x_range = [
            lo - (pad if lo < 0 else 0),
            hi + (pad if hi > 0 else 0)
        ]

        f_ = go.Figure(
            go.Bar(
                x=vals,
                y=names,
                orientation="h",
                marker=dict(
                    color=colors,
                    line=dict(color=line_colors, width=line_widths)
                ),
                text=[fmt(v, decimals) for v in vals],
                textposition="outside",
                textfont=dict(size=11, color=text_colors),
                cliponaxis=False,
                hovertemplate=(
                    "%{y}<br>" + hover_label + ": %{x:.4f}<extra></extra>"
                )
            )
        )

        f_.update_layout(
            height=max(320, 28 * len(d_) + 80),
            margin=dict(l=4, r=20, t=8, b=8),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="white",
            xaxis=dict(
                title=axis_title,
                range=x_range,
                zeroline=True,
                zerolinecolor="#9AA59D",
                gridcolor="#EDF1ED"
            ),
            yaxis=dict(
                title="",
                categoryorder="array",
                categoryarray=names,
                tickmode="array",
                tickvals=names,
                ticktext=tick_text,
                tickfont=dict(size=11),
                automargin=True
            ),
            showlegend=False,
            bargap=0.25
        )

        return style_fig(f_)

    chart_left, chart_right = st.columns(2, gap="large")

    with chart_left:

        st.markdown("**Nilai Nearest Neighbor Ratio per Kabupaten/Kota**")

        f_nna = make_bar(
            df_master,
            "nnr",
            lambda r: GREEN2,
            "Nilai Nearest Neighbor Ratio",
            "Nearest Neighbor Ratio",
            3
        )

        if f_nna is not None:
            st.plotly_chart(
                f_nna,
                use_container_width=True,
                config={"displayModeBar": False}
            )
        else:
            st.caption("Nilai Nearest Neighbor Ratio belum tersedia.")

    with chart_right:

        st.markdown("**Nilai Local Moran's I per Kabupaten/Kota**")

        f_moran = make_bar(
            df_master,
            "moran_ii",
            lambda r: COLORS.get(r["kode_lisa"], GRAY),
            "Nilai Local Moran's I",
            "Nilai Local Moran's I",
            4
        )

        if f_moran is not None:
            st.plotly_chart(
                f_moran,
                use_container_width=True,
                config={"displayModeBar": False}
            )
        else:
            st.caption("Nilai Local Moran's I belum tersedia.")

    # =========================================================================
    # HASIL NNA DAN MORAN
    # =========================================================================

    selected_region = st.session_state["wilayah_terpilih"]
    selected_category = st.session_state["kategori_lisa_filter"]

    st.markdown("---")

    if selected_region == ALL_REGION:

        st.markdown(
            '<div class="section-title">'
            'Hasil NNA & Moran’s I — Keseluruhan Wilayah'
            '</div>',
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            f'<div class="section-title">'
            f'Hasil NNA & Moran’s I — {nama_tampil.get(selected_region, selected_region)}'
            f'</div>',
            unsafe_allow_html=True
        )

    # NNA
    col_a, col_b = st.columns(2)

    with col_a:

        st.markdown("**Nearest Neighbor Analysis (NNA)**")

        if df_nna is not None and col_nna_region:

            nna_view = df_nna.copy()

            if selected_region != ALL_REGION:
                nna_view = nna_view[
                    nna_view[col_nna_region].apply(clean_region)
                    == selected_region
                ]

            elif selected_category != ALL_CATEGORY:
                selected_regions = df_master.loc[
                    df_master["kode_lisa"] == selected_category,
                    "wilayah"
                ].tolist()

                nna_view = nna_view[
                    nna_view[col_nna_region].apply(clean_region).isin(
                        selected_regions
                    )
                ]

            st.dataframe(
                friendly_df(nna_view),
                use_container_width=True,
                height=260,
                hide_index=True
            )

        else:
            st.info("File NNA belum ditemukan.")

    # LOCAL MORAN
    with col_b:

        st.markdown("**Local Moran's I / LISA**")

        if df_lisa is not None and col_lisa_region:

            lisa_view = df_lisa.copy()

            if selected_region != ALL_REGION:
                lisa_view = lisa_view[
                    lisa_view[col_lisa_region].apply(clean_region)
                    == selected_region
                ]

            elif selected_category != ALL_CATEGORY:
                selected_regions = df_master.loc[
                    df_master["kode_lisa"] == selected_category,
                    "wilayah"
                ].tolist()

                lisa_view = lisa_view[
                    lisa_view[col_lisa_region].apply(clean_region).isin(
                        selected_regions
                    )
                ]

            st.dataframe(
                friendly_df(lisa_view),
                use_container_width=True,
                height=260,
                hide_index=True
            )

        else:
            st.info("File Local Moran's I belum ditemukan.")

    # GLOBAL MORAN
    if df_global is not None and not df_global.empty:

        st.markdown("**Global Moran's I — Provinsi Riau**")

        st.dataframe(
            friendly_df(df_global),
            use_container_width=True,
            hide_index=True
        )

    # =========================================================================
    # TREN HOTSPOT BULANAN
    # =========================================================================

    if df_daily is not None and not df_daily.empty:

        date_col = find_col(
            df_daily,
            ["acq_date", "tanggal", "date"]
        )

        region_col = find_col(
            df_daily,
            ["NAME_2", "Kabupaten", "Kab_Kota", "Wilayah"]
        )

        count_col = find_col(
            df_daily,
            ["jumlah_hotspot", "total_hotspot", "hotspot"]
        )

        if date_col and region_col and count_col:

            daily = df_daily.copy()

            daily["tanggal"] = pd.to_datetime(
                daily[date_col],
                dayfirst=True,
                errors="coerce"
            )

            daily["wilayah"] = daily[
                region_col
            ].apply(clean_region)

            daily["hotspot"] = daily[
                count_col
            ].apply(to_float)

            if selected_region != ALL_REGION:

                daily = daily[
                    daily["wilayah"] == selected_region
                ]

            elif selected_category != ALL_CATEGORY:

                selected_regions = df_master.loc[
                    df_master["kode_lisa"] == selected_category,
                    "wilayah"
                ].tolist()

                daily = daily[
                    daily["wilayah"].isin(selected_regions)
                ]

            daily = daily.dropna(
                subset=["tanggal"]
            )

            if not daily.empty:

                monthly = (
                    daily.groupby(
                        daily["tanggal"].dt.to_period("M")
                    )["hotspot"]
                    .sum()
                    .reset_index()
                )

                monthly["periode"] = (
                    monthly["tanggal"].dt.to_timestamp()
                )

                fig_trend = go.Figure(
                    go.Scatter(
                        x=monthly["periode"],
                        y=monthly["hotspot"],
                        mode="lines+markers",
                        line=dict(
                            color=GREEN2,
                            width=2.5
                        ),
                        marker=dict(
                            color=GREEN,
                            size=6
                        ),
                        name="Hotspot Bulanan"
                    )
                )

                fig_trend.update_layout(
                    title="Tren Hotspot Bulanan (2021–2025)",
                    height=320,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="white",
                    margin=dict(l=15, r=15, t=45, b=15),
                    xaxis=dict(showgrid=False),
                    yaxis=dict(
                        title="Jumlah Hotspot",
                        gridcolor="#EDF1ED"
                    )
                )

                st.plotly_chart(
                    style_fig(fig_trend),
                    use_container_width=True
                )

                # ---------------------------------------------------------
                # PENJELASAN PERKEMBANGAN HOTSPOT 
                # ---------------------------------------------------------
                daily["hotspot"] = daily["hotspot"].fillna(0)
                daily["tahun"] = daily["tanggal"].dt.year
                daily["bulan"] = daily["tanggal"].dt.month
                daily["periode"] = daily["tanggal"].dt.to_period("M")

                total_all = daily["hotspot"].sum()
                by_year = daily.groupby("tahun")["hotspot"].sum()
                by_period = daily.groupby("periode")["hotspot"].sum()
                by_month_no = daily.groupby("bulan")["hotspot"].sum()

                y_max = int(by_year.idxmax())
                y_min = int(by_year.idxmin())
                p_max = by_period.idxmax()

                top_months = (
                    by_month_no.sort_values(ascending=False)
                    .head(3).index.tolist()
                )
                top_months_txt = ", ".join(
                    BULAN[m] for m in top_months[:-1]
                ) + (
                    f", dan {BULAN[top_months[-1]]}"
                    if len(top_months) > 1 else BULAN[top_months[0]]
                )

                if selected_region != ALL_REGION:
                    scope_txt = (
                        f" di {nama_tampil.get(selected_region, selected_region)}"
                    )
                elif selected_category != ALL_CATEGORY:
                    scope_txt = (
                        f" pada wilayah berkategori {selected_category} "
                        f"({LABELS[selected_category]})"
                    )
                else:
                    scope_txt = " di seluruh Provinsi Riau"

                st.markdown("**Penjelasan perkembangan hotspot**")

                st.markdown(
                    f"Selama {int(by_year.index.min())}–{int(by_year.index.max())} "
                    f"tercatat **{fmt(total_all, 0)}** titik hotspot{scope_txt}. "
                    f"Jumlah tahunan tertinggi terjadi pada **{y_max}** "
                    f"({fmt(by_year[y_max], 0)} titik) dan terendah pada **{y_min}** "
                    f"({fmt(by_year[y_min], 0)} titik). "
                    f"Puncak bulanan terjadi pada **{BULAN[p_max.month]} {p_max.year}** "
                    f"({fmt(by_period[p_max], 0)} titik). "
                    f"Secara musiman, hotspot paling banyak muncul pada bulan "
                    f"{top_months_txt}."
                )

                per_kab = (
                    daily.groupby(["wilayah", "tahun"])["hotspot"]
                    .sum().unstack(fill_value=0)
                )
                per_kab_period = daily.groupby(["wilayah", "periode"])["hotspot"].sum()

                lines = []

                for w in per_kab.sum(axis=1).sort_values(ascending=False).index:
                    row_y = per_kab.loc[w]
                    series_p = per_kab_period.loc[w]
                    pm = series_p.idxmax()

                    per_tahun = " · ".join(
                        f"{int(y)}: {fmt(row_y[y], 0)}" for y in row_y.index
                    )

                    lines.append(
                        f"- **{nama_tampil.get(w, w.title())}** — total "
                        f"{fmt(row_y.sum(), 0)} titik. Per tahun: {per_tahun}. "
                        f"Tahun tertinggi {int(row_y.idxmax())}; bulan puncak "
                        f"{BULAN[pm.month]} {pm.year} ({fmt(series_p[pm], 0)} titik)."
                    )

                st.markdown(
                    "**Perkembangan per kabupaten/kota**\n\n" + "\n".join(lines)
                )


# =============================================================================
# HALAMAN 2
# =============================================================================

with tab2:

    st.markdown(
        '<div class="section-title">'
        'Klasifikasi Random Forest'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-sub">'
        'Prediksi ada/tidaknya hotspot harian per kabupaten/kota '
        '(Model 4: NDVI, curah hujan, riwayat hotspot 1–2 hari, serta NDVI dan '
        'curah hujan 1 hari sebelumnya). Latih 2021–2023 · Validasi 2024 · Uji 2025.'
        '</div>',
        unsafe_allow_html=True
    )

    # -------------------------------------------------------------------------
    # LIBRARY MODEL
    # -------------------------------------------------------------------------
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.inspection import permutation_importance
        from sklearn.metrics import (
            average_precision_score,
            balanced_accuracy_score,
            confusion_matrix,
            f1_score,
            precision_score,
            recall_score
        )
        from plotly.subplots import make_subplots
        SKLEARN_OK = True
    except ImportError:
        SKLEARN_OK = False

    if not SKLEARN_OK:
        st.error(
            "Library scikit-learn belum terpasang. "
            "Jalankan di terminal: pip install scikit-learn"
        )
        st.stop()

    # -------------------------------------------------------------------------
    # KONFIGURASI MODEL 
    # -------------------------------------------------------------------------
    RF_FEATURES = [
        "NDVI", "curah_hujan", "lag_1", "lag_2",
        "NDVI_lag_1", "curah_hujan_lag_1"
    ]

    RF_FEATURE_LABEL = {
        "NDVI": "NDVI",
        "curah_hujan": "Curah hujan",
        "lag_1": "Hotspot 1 hari sebelumnya",
        "lag_2": "Hotspot 2 hari sebelumnya",
        "NDVI_lag_1": "NDVI 1 hari sebelumnya",
        "curah_hujan_lag_1": "Curah hujan 1 hari sebelumnya"
    }

    RF_PARAMS = dict(
        n_estimators=500,
        max_depth=5,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    RF_THRESHOLD = 0.49   # threshold F1 terbaik pada validasi 2024
    TEST_YEAR = 2025      

    def lower_label(s):
        """Huruf kecil di awal kalimat, kecuali singkatan NDVI."""
        return s if s.startswith("NDVI") else s[0].lower() + s[1:]

    # -------------------------------------------------------------------------
    # MEMUAT DATA RANDOM FOREST
    # -------------------------------------------------------------------------
    PATH_RF = (
        find_file("DATA FIX RANDOM FOREST NEW.csv")
        or find_file("DATA FIX RANDOM FOREST.csv")
    )

    df_rf_raw = read_csv_flex(PATH_RF) if PATH_RF is not None else None

    if df_rf_raw is None:
        st.warning(
            "File 'DATA FIX RANDOM FOREST NEW.csv' tidak ditemukan di folder proyek. "
            "Letakkan file tersebut di folder yang sama dengan app.py, "
            "atau unggah di bawah ini."
        )

        uploaded = st.file_uploader(
            "Unggah DATA FIX RANDOM FOREST NEW.csv",
            type=["csv"],
            key="rf_upload"
        )

        if uploaded is None:
            st.stop()

        raw_bytes = uploaded.getvalue()

        for _sep in [";", ",", "\t"]:
            try:
                _tmp = pd.read_csv(
                    io.BytesIO(raw_bytes),
                    sep=_sep,
                    encoding="utf-8-sig"
                )
                if _tmp.shape[1] > 1:
                    df_rf_raw = _tmp
                    break
            except Exception:
                continue

        if df_rf_raw is None:
            st.error("File yang diunggah tidak dapat dibaca sebagai CSV.")
            st.stop()

        df_rf_raw.columns = [str(c).strip() for c in df_rf_raw.columns]

    c_date = find_col(df_rf_raw, ["tanggal", "acq_date", "date"])
    c_kab = find_col(df_rf_raw, ["kabupaten", "Kab_Kota", "NAME_2", "Wilayah"])
    c_hs = find_col(df_rf_raw, ["jumlah_hotspot", "total_hotspot", "hotspot"])
    c_ndvi = find_col(df_rf_raw, ["NDVI"])
    c_rain = find_col(df_rf_raw, ["curah_hujan", "curahhujan", "rainfall"])

    if not all([c_date, c_kab, c_hs, c_ndvi, c_rain]):
        st.error(
            "Kolom data tidak lengkap. Dibutuhkan: tanggal, kabupaten, "
            "jumlah_hotspot, NDVI, curah_hujan. "
            f"Kolom yang terbaca: {list(df_rf_raw.columns)}"
        )
        st.stop()

    def _num(series):
        return pd.to_numeric(
            series.astype(str).str.strip().str.replace(",", ".", regex=False),
            errors="coerce"
        )

    _tgl = pd.to_datetime(df_rf_raw[c_date], format="%d/%m/%Y", errors="coerce")

    if _tgl.isna().mean() > 0.05:
        _tgl = pd.to_datetime(df_rf_raw[c_date], dayfirst=True, errors="coerce")

    df_rf = pd.DataFrame({
        "tanggal": _tgl,
        "kabupaten": df_rf_raw[c_kab].astype(str).str.strip(),
        "jumlah_hotspot": _num(df_rf_raw[c_hs]),
        "NDVI": _num(df_rf_raw[c_ndvi]),
        "curah_hujan": _num(df_rf_raw[c_rain])
    }).dropna().reset_index(drop=True)

    # -------------------------------------------------------------------------
    # PELATIHAN MODEL & PREDIKSI 
    # -------------------------------------------------------------------------
    @st.cache_data(show_spinner="Melatih model Random Forest (hanya pertama kali)...")
    def rf_fit_predict(data):
        d = data.copy()

        d["target_hotspot"] = (d["jumlah_hotspot"] > 0).astype(int)
        d = d.sort_values(["kabupaten", "tanggal"]).reset_index(drop=True)

        grp = d.groupby("kabupaten")

        d["lag_1"] = grp["target_hotspot"].shift(1)
        d["lag_2"] = grp["target_hotspot"].shift(2)
        d["NDVI_lag_1"] = grp["NDVI"].shift(1)
        d["curah_hujan_lag_1"] = grp["curah_hujan"].shift(1)

        dm = d.dropna(subset=RF_FEATURES + ["target_hotspot"]).copy()
        dm["tahun"] = dm["tanggal"].dt.year
        dm["bulan"] = dm["tanggal"].dt.month

        train = dm[dm["tahun"] <= 2023]
        test = dm[dm["tahun"] == 2025]

        model = RandomForestClassifier(**RF_PARAMS)
        model.fit(train[RF_FEATURES], train["target_hotspot"])

        dm["proba"] = model.predict_proba(dm[RF_FEATURES])[:, 1]
        dm["pred"] = (dm["proba"] >= RF_THRESHOLD).astype(int)

        imp = pd.DataFrame({
            "Fitur": RF_FEATURES,
            "Perm_mean": np.nan,
            "Perm_std": np.nan
        })

        # Permutation importance pada data uji 2025 (menggunakan scoring PR-AUC)
        if len(test) > 0 and test["target_hotspot"].nunique() == 2:
            perm = permutation_importance(
                model,
                test[RF_FEATURES],
                test["target_hotspot"],
                scoring="average_precision",
                n_repeats=10,
                random_state=42,
                n_jobs=-1
            )
            imp["Perm_mean"] = perm.importances_mean
            imp["Perm_std"] = perm.importances_std

        return dm.reset_index(drop=True), imp

    if df_rf.empty:
        st.error("Data Random Forest kosong setelah dibersihkan.")
        st.stop()

    dm, imp_df = rf_fit_predict(df_rf)

    if TEST_YEAR not in dm["tahun"].unique():
        st.error("Data tahun 2025 tidak ditemukan pada file Random Forest.")
        st.stop()

        # -------------------------------------------------------------------------
    # FILTER (Kabupaten/Kota) 
    # -------------------------------------------------------------------------
    kab_list = sorted(dm["kabupaten"].unique().tolist())

    if st.session_state.get("rf_kab") not in [ALL_REGION] + kab_list:
        st.session_state["rf_kab"] = ALL_REGION

    def rf_reset():
        st.session_state["rf_kab"] = ALL_REGION

    fc1, fc2 = st.columns([1.5, 0.6])

    with fc1:
        st.selectbox(
            "Kabupaten/Kota",
            [ALL_REGION] + kab_list,
            key="rf_kab"
        )

    with fc2:
        st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        st.button("↺ Reset", on_click=rf_reset, use_container_width=True, key="rf_reset_btn")

    sel_months = list(range(1, 13))   

    sel_kab = st.session_state["rf_kab"]

    view_all = dm[
        (dm["tahun"] == TEST_YEAR) & dm["bulan"].isin(sel_months)
    ].copy()

    view = (
        view_all
        if sel_kab == ALL_REGION
        else view_all[view_all["kabupaten"] == sel_kab].copy()
    )

    if view.empty:
        st.warning("Tidak ada data untuk kombinasi filter ini.")
        st.stop()

    n_obs = len(view)
    n_pos = int(view["target_hotspot"].sum())

    st.markdown(
        f'<span class="pill">Tahun: 2025 - Data Uji</span>'
        f'<span class="pill">{"12 bulan" if len(sel_months) == 12 else BULAN[sel_months[0]]}</span>'
        f'<span class="pill">{"12 Kabupaten/Kota" if sel_kab == ALL_REGION else sel_kab}</span>'
        f'<span class="pill">{fmt(n_obs, 0)} observasi · {fmt(n_pos, 0)} hari hotspot</span>',
        unsafe_allow_html=True
    )

    # Penjelasan pembagian data latih, validasi, dan uji 
    n_train = int((dm["tahun"] <= 2023).sum())
    n_val = int((dm["tahun"] == 2024).sum())
    n_test = int((dm["tahun"] == 2025).sum())
    n_all = max(n_train + n_val + n_test, 1)

    st.markdown(
        f"""
<div class="panel-card" style="margin-top:.8rem;">
<b>Pembagian data menjadi latih 2021–2023, validasi 2024, dan uji 2025?</b><br>
<span style="font-size:.88rem;">
Pembagian data dilakukan secara kronologis berdasarkan tahun pengamatan untuk mempertahankan urutan waktu dan mencegah 
kebocoran informasi dari periode mendatang. Data dibagi menjadi tiga kelompok, yaitu data pelatihan periode 2021–2023 
untuk mempelajari pola hotspot, data validasi tahun 2024 untuk menentukan konfigurasi model dan nilai threshold, serta 
data pengujian tahun 2025 untuk mengevaluasi kemampuan generalisasi model pada periode yang belum pernah digunakan 
selama proses pengembangan. Oleh karena itu, hasil evaluasi akhir difokuskan pada data tahun 2025.
</span>
</div>
""",
        unsafe_allow_html=True
    )

    # -------------------------------------------------------------------------
    # KPI EVALUASI 
    # -------------------------------------------------------------------------
    def rf_metrics(d):
        res = {
            "f1": np.nan, "recall": np.nan, "precision": np.nan,
            "bal": np.nan, "prauc": np.nan
        }

        y = d["target_hotspot"].to_numpy()
        p = d["pred"].to_numpy()
        pr = d["proba"].to_numpy()

        if len(y) == 0 or y.sum() == 0:
            return res

        res["f1"] = f1_score(y, p, zero_division=0)
        res["recall"] = recall_score(y, p, zero_division=0)
        res["precision"] = precision_score(y, p, zero_division=0)

        if len(np.unique(y)) == 2:
            res["bal"] = balanced_accuracy_score(y, p)

        res["prauc"] = average_precision_score(y, pr)

        return res

    mt = rf_metrics(view)

    st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)

    k1, k2, k3, k4, k5 = st.columns(5)

    k1.metric("F1-Score (Ada Hotspot)", fmt(mt["f1"], 3))
    k2.metric("Recall (Sensitivitas)", fmt(mt["recall"], 3))
    k3.metric("Precision", fmt(mt["precision"], 3))
    k4.metric("Balanced Accuracy", fmt(mt["bal"], 3))
    k5.metric("PR-AUC", fmt(mt["prauc"], 3))

    if n_pos == 0:
        st.caption(
            "Tidak ada hari hotspot aktual pada pilihan ini, sehingga metrik klasifikasi tidak dapat dihitung."
        )

    st.markdown("---")

    # -------------------------------------------------------------------------
    # BARIS 1: FEATURE IMPORTANCE + RISIKO (kiri) | CONFUSION MATRIX (kanan)
    # -------------------------------------------------------------------------
    left, right = st.columns([1.5, 1], gap="large")

    with left:

        st.markdown("**Feature Importance (Random Forest Model 4)**")

        d_imp = imp_df.dropna(subset=["Perm_mean"]).sort_values(
            "Perm_mean", ascending=True
        )

        if d_imp.empty:
            st.caption("Permutation importance membutuhkan data uji 2025.")
        else:
            imp_names = [RF_FEATURE_LABEL[f] for f in d_imp["Fitur"]]
            imp_vals = d_imp["Perm_mean"].tolist()
            imp_colors = [
                ORANGE if i == len(imp_vals) - 1 else GREEN2
                for i in range(len(imp_vals))
            ]

            fig_imp = go.Figure(
                go.Bar(
                    x=imp_vals,
                    y=imp_names,
                    orientation="h",
                    marker_color=imp_colors,
                    error_x=dict(
                        type="data",
                        array=d_imp["Perm_std"].tolist(),
                        visible=True,
                        color="#444444",
                        thickness=1.4
                    ),
                    text=[fmt(v, 4) for v in imp_vals],
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="%{y}<br>Skor: %{x:.4f}<extra></extra>"
                )
            )

            hi_imp = max(imp_vals) if imp_vals else 1

            fig_imp.update_layout(
                height=310,
                margin=dict(l=4, r=30, t=8, b=8),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="white",
                xaxis=dict(
                    title="Penurunan PR-AUC saat faktor diacak",
                    range=[0, hi_imp * 1.3],
                    gridcolor="#EDF1ED"
                ),
                yaxis=dict(title="", automargin=True, tickfont=dict(size=11)),
                showlegend=False,
                bargap=0.3
            )

            st.plotly_chart(
                style_fig(fig_imp),
                use_container_width=True,
                config={"displayModeBar": False}
            )

            top3 = (
                d_imp.sort_values("Perm_mean", ascending=False)
                .head(3)["Fitur"].tolist()
            )
            top3_names = [lower_label(RF_FEATURE_LABEL[f]) for f in top3]

            if len(top3_names) >= 3:
                top3_txt = (
                    f"{top3_names[0]}, lalu {top3_names[1]}, dan {top3_names[2]}"
                )
            else:
                top3_txt = ", ".join(top3_names)

            st.markdown(
                f"""
<div class="panel-card">
<b>Informasi grafik :</b><br>
<span style="font-size:.88rem;">
Grafik ini menunjukkan faktor apa yang paling dipakai model untuk menebak ada atau
tidaknya hotspot. Pengukurannya dilakukan pada data uji 2025.
<b>Hasil pada model ini</b>: faktor paling berpengaruh adalah {top3_txt}.
</span>
</div>
""",
                unsafe_allow_html=True
            )

        # Distribusi risiko per kabupaten/kota 
        st.markdown("**Distribusi Risiko Hotspot per Kabupaten/Kota**")

        risk_mode = st.radio(
            "Ukuran risiko",
            [
                "Rata-rata probabilitas prediksi (%)",
                "Jumlah hari prediksi hotspot",
                "Jumlah hari hotspot aktual"
            ],
            horizontal=True,
            key="rf_risk_mode",
            label_visibility="collapsed"
        )

        agg = (
            view_all.groupby("kabupaten")
            .agg(
                prob=("proba", "mean"),
                pred_days=("pred", "sum"),
                act_days=("target_hotspot", "sum")
            )
            .reset_index()
        )

        agg["prob"] = agg["prob"] * 100

        risk_col = {
            "Rata-rata probabilitas prediksi (%)": "prob",
            "Jumlah hari prediksi hotspot": "pred_days",
            "Jumlah hari hotspot aktual": "act_days"
        }[risk_mode]

        agg = agg.sort_values(risk_col, ascending=False).reset_index(drop=True)

        risk_colors = []
        for i, k in enumerate(agg["kabupaten"]):
            if sel_kab != ALL_REGION:
                risk_colors.append(
                    ORANGE if k == sel_kab else hex_to_rgba(GREEN2, 0.25)
                )
            else:
                risk_colors.append(ORANGE if i < 3 else GREEN2)

        risk_dec = 1 if risk_col == "prob" else 0

        fig_risk = go.Figure(
            go.Bar(
                x=agg["kabupaten"].tolist(),
                y=agg[risk_col].tolist(),
                marker_color=risk_colors,
                text=[fmt(v, risk_dec) for v in agg[risk_col]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{x}<br>" + risk_mode + ": %{y:,.1f}<extra></extra>"
            )
        )

        fig_risk.update_layout(
            height=340,
            margin=dict(l=4, r=10, t=20, b=8),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="white",
            xaxis=dict(title="", tickangle=-35, tickfont=dict(size=11)),
            yaxis=dict(
                title=risk_mode,
                gridcolor="#EDF1ED",
                range=[0, max(agg[risk_col].max() * 1.18, 1)]
            ),
            showlegend=False,
            bargap=0.3
        )

        st.plotly_chart(
            style_fig(fig_risk),
            use_container_width=True,
            config={"displayModeBar": False}
        )

        st.caption(
            "Menampilkan seluruh 12 wilayah pada tahun 2025 dan bulan terpilih, "
            + (
                "wilayah yang dipilih disorot warna orange."
                if sel_kab != ALL_REGION
                else "tiga wilayah dengan nilai tertinggi diberi warna oranye."
            )
        )

    with right:

        st.markdown("**Confusion Matrix (Klasifikasi Hotspot)**")

        cm = confusion_matrix(
            view["target_hotspot"], view["pred"], labels=[0, 1]
        )

        row_sum = cm.sum(axis=1, keepdims=True)
        cm_pct = np.divide(
            cm, row_sum,
            out=np.zeros_like(cm, dtype=float),
            where=row_sum > 0
        ) * 100

        cm_tag = [["TN", "FP"], ["FN", "TP"]]
        cm_names = ["Tidak Ada Hotspot", "Ada Hotspot"]

        fig_cm = go.Figure(
            go.Heatmap(
                z=cm_pct,
                x=cm_names,
                y=cm_names,
                colorscale=[[0, "#FFFFFF"], [1, GREEN2]],
                zmin=0,
                zmax=100,
                showscale=False,
                xgap=3,
                ygap=3,
                hoverinfo="skip"
            )
        )

        for i in range(2):
            for j in range(2):
                pct_txt = (
                    f"{fmt(cm_pct[i, j], 1)}%" if row_sum[i, 0] > 0 else "—"
                )
                fig_cm.add_annotation(
                    x=cm_names[j],
                    y=cm_names[i],
                    text=(
                        f"<b>{fmt(cm[i, j], 0)}</b>"
                        + f"<br>{cm_tag[i][j]} · {pct_txt}"
                    ),
                    showarrow=False,
                    font=dict(
                        size=13,
                        color="#FFFFFF" if cm_pct[i, j] >= 55 else TEXT
                    )
                )

        fig_cm.update_layout(
            height=400,
            margin=dict(l=4, r=4, t=8, b=8),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="white",
            xaxis=dict(title="Prediksi", side="top", tickfont=dict(size=11)),
            yaxis=dict(
                title="Aktual",
                autorange="reversed",
                tickangle=-90,
                tickfont=dict(size=11)
            )
        )

        st.plotly_chart(
            style_fig(fig_cm),
            use_container_width=True,
            config={"displayModeBar": False}
        )

        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

        cm_hasil = ""
        if (fn + tp) > 0:
            cm_hasil = (
                f"<b>Pada pilihan ini</b>: dari {fmt(fn + tp, 0)} hari yang benar-benar "
                f"ada hotspot, model berhasil menangkap {fmt(tp, 0)} hari "
                f"({fmt(tp / (fn + tp) * 100, 1)}%) dan melewatkan {fmt(fn, 0)} hari. "
                f"Model juga memberi {fmt(fp, 0)} alarm palsu pada hari yang sebenarnya "
                f"tidak ada hotspot."
            )

        st.markdown(
            f"""
<div class="panel-card">
<b>Informasi confusion matrix</b><br>
<span style="font-size:.88rem;">
Baris menunjukkan kenyataan (Aktual) dan kolom menunjukkan tebakan model (Prediksi).
Angka besar adalah jumlah hari-wilayah, sedangkan persentase dihitung dari total
tiap baris.<br>
</span>
</div>
""",
            unsafe_allow_html=True
        )

        st.markdown("<div style='height:.8rem'></div>", unsafe_allow_html=True)

        fitur_txt = "; ".join(
            lower_label(RF_FEATURE_LABEL[f]) for f in RF_FEATURES
        )

        st.markdown(
            f"""
<div class="panel-card">
<b>Ringkasan Model</b><br>
<span style="font-size:.88rem;">
<b>Metode</b>: Random Forest<br>
<b>Kedalaman maksimum pohon</b>: {RF_PARAMS['max_depth']} tingkat.<br>
<b>Minimal data pada ujung cabang</b>: {RF_PARAMS['min_samples_leaf']} observasi.<br>
<b>Penyeimbangan kelas</b>: otomatis.<br>
<b>Batas prediksi</b>: {fmt(RF_THRESHOLD, 2)}, hari diprediksi "Ada Hotspot" sebesar {fmt(RF_THRESHOLD * 100, 0)}%<br>
<b>Faktor yang dipakai</b>: {fitur_txt}.
</span>
</div>
""",
            unsafe_allow_html=True
        )

    st.markdown("---")

    # -------------------------------------------------------------------------
    # POLA WAKTU: PROBABILITAS PREDIKSI vs NDVI & CURAH HUJAN
    # -------------------------------------------------------------------------
    st.markdown(
        '<div class="section-title">Tren Risiko Hotspot, NDVI dan Curah Hujan</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-sub">'
        'Grafik ini bertujuan melihat apakah naik-turunnya risiko hotspot menurut model '
        'sejalan dengan kejadian hotspot yang sebenarnya, serta bagaimana kondisi curah '
        'hujan dan NDVI (tingkat kehijauan vegetasi) pada waktu yang sama. '
        'Bagian atas membandingkan peluang hotspot menurut model dengan persentase hari '
        'yang benar-benar ber-hotspot. Bagian bawah menampilkan curah hujan dan NDVI per bulan. '
        '</div>',
        unsafe_allow_html=True
    )

    tr = view.copy()

    tr["periode"] = tr["tanggal"].dt.to_period("M").dt.to_timestamp()

    trend = (
        tr.groupby("periode")
        .agg(
            prob=("proba", "mean"),
            act=("target_hotspot", "mean"),
            rain=("curah_hujan", "mean"),
            ndvi=("NDVI", "mean")
        )
        .reset_index()
        .sort_values("periode")
        .reset_index(drop=True)
    )

    fig_tr = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        row_heights=[0.55, 0.45],
        specs=[[{}], [{"secondary_y": True}]]
    )

    fig_tr.add_trace(
        go.Scatter(
            x=trend["periode"],
            y=trend["prob"] * 100,
            mode="lines+markers",
            name="Rata-rata probabilitas prediksi (%)",
            line=dict(color=GREEN2, width=2.5),
            marker=dict(size=6)
        ),
        row=1, col=1
    )

    fig_tr.add_trace(
        go.Scatter(
            x=trend["periode"],
            y=trend["act"] * 100,
            mode="lines+markers",
            name="Hari hotspot aktual (%)",
            line=dict(color=ORANGE, width=2.5, dash="dot"),
            marker=dict(size=6)
        ),
        row=1, col=1
    )

    fig_tr.add_trace(
        go.Bar(
            x=trend["periode"],
            y=trend["rain"],
            name="Curah hujan rata-rata (mm/hari)",
            marker_color=hex_to_rgba(BLUE, 0.45)
        ),
        row=2, col=1, secondary_y=False
    )

    fig_tr.add_trace(
        go.Scatter(
            x=trend["periode"],
            y=trend["ndvi"],
            mode="lines+markers",
            name="NDVI rata-rata",
            line=dict(color=GREEN, width=2.2),
            marker=dict(size=5)
        ),
        row=2, col=1, secondary_y=True
    )

    fig_tr.update_yaxes(
        title_text="Hotspot (%)", gridcolor="#EDF1ED", row=1, col=1
    )
    fig_tr.update_yaxes(
        title_text="Curah hujan (mm)", gridcolor="#EDF1ED",
        row=2, col=1, secondary_y=False
    )
    fig_tr.update_yaxes(
        title_text="NDVI", showgrid=False,
        row=2, col=1, secondary_y=True
    )

    fig_tr.update_layout(
        height=560,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="left", x=0
        ),
        bargap=0.25
    )

    st.plotly_chart(
        style_fig(fig_tr),
        use_container_width=True,
        config={"displayModeBar": False}
    )

    # Penjelasan grafik tren 
    def nama_bulan(ts):
        return BULAN[pd.Timestamp(ts).month]

    temuan = []

    if len(trend) >= 2:
        i_act = int(trend["act"].idxmax())
        i_prob = int(trend["prob"].idxmax())

        if i_act == i_prob:
            temuan.append(
                f"- Hotspot aktual dan skor risiko model sama-sama paling tinggi pada "
                f"**{nama_bulan(trend.loc[i_act, 'periode'])}** "
                f"({fmt(trend.loc[i_act, 'act'] * 100, 1)}% hari ber-hotspot; skor risiko "
                f"model {fmt(trend.loc[i_act, 'prob'] * 100, 1)}%). Model berhasil "
                f"menangkap waktu puncaknya."
            )
        else:
            temuan.append(
                f"- Hotspot aktual paling tinggi pada "
                f"**{nama_bulan(trend.loc[i_act, 'periode'])}** "
                f"({fmt(trend.loc[i_act, 'act'] * 100, 1)}% hari ber-hotspot), sedangkan "
                f"skor risiko model paling tinggi pada "
                f"**{nama_bulan(trend.loc[i_prob, 'periode'])}** "
                f"({fmt(trend.loc[i_prob, 'prob'] * 100, 1)}%). Puncak prediksi dan "
                f"kejadian tidak jatuh pada bulan yang sama."
            )

        temuan.append(
            f"- Pada bulan hotspot aktual tertinggi, curah hujan rata-rata "
            f"{fmt(trend.loc[i_act, 'rain'], 1)} mm/hari (rata-rata seluruh bulan "
            f"terpilih {fmt(trend['rain'].mean(), 1)} mm/hari) dan NDVI "
            f"{fmt(trend.loc[i_act, 'ndvi'], 3)} (rata-rata "
            f"{fmt(trend['ndvi'].mean(), 3)})."
        )

    if len(trend) >= 4:
        r_rain = trend["act"].corr(trend["rain"], method="spearman")
        r_ndvi = trend["act"].corr(trend["ndvi"], method="spearman")

        if pd.notna(r_rain):
            if r_rain <= -0.3:
                kal_rain = (
                    "Curah hujan dan hotspot aktual cenderung berlawanan arah: "
                    "pada bulan dengan hujan lebih sedikit, persentase hari ber-hotspot "
                    "cenderung lebih tinggi."
                )
            elif r_rain >= 0.3:
                kal_rain = (
                    "Curah hujan dan hotspot aktual cenderung searah: pada bulan "
                    "dengan hujan lebih banyak, persentase hari ber-hotspot juga "
                    "cenderung lebih tinggi."
                )
            else:
                kal_rain = (
                    "Curah hujan belum menunjukkan pola yang jelas terhadap hotspot aktual."
                )
            temuan.append(f"- {kal_rain}")

        if pd.notna(r_ndvi):
            if r_ndvi <= -0.3:
                kal_ndvi = (
                    "NDVI dan hotspot aktual cenderung berlawanan arah: pada bulan "
                    "dengan NDVI lebih rendah, hotspot cenderung lebih banyak."
                )
            elif r_ndvi >= 0.3:
                kal_ndvi = (
                    "NDVI dan hotspot aktual cenderung searah: pada bulan dengan NDVI "
                    "lebih tinggi, hotspot juga cenderung lebih banyak."
                )
            else:
                kal_ndvi = (
                    "NDVI belum menunjukkan pola yang jelas terhadap hotspot aktual."
                )
            temuan.append(f"- {kal_ndvi}")

        temuan.append(
            "- Pola di atas menggambarkan keterkaitan pada data, bukan bukti sebab-akibat."
        )
    else:
        temuan.append(
            "- Pilih \"Semua Bulan\" untuk melihat pola antar bulan secara lengkap."
        )

    st.markdown(
        "**Cara membaca grafik**\n\n"
        "- **Panel atas**: garis hijau adalah peluang hotspot menurut model, garis oranye "
        "putus-putus adalah persentase hari yang benar-benar ber-hotspot. Jika keduanya "
        "naik dan turun bersamaan, model mengikuti pola kejadian yang sebenarnya.\n"
        "- Garis hijau umumnya lebih tinggi daripada garis oranye karena model dilatih "
        "dengan memberi bobot lebih pada hari ber-hotspot yang jumlahnya sedikit. Baca "
        "garis hijau sebagai skor risiko relatif antar bulan, bukan peluang sebenarnya.\n"
        "- **Panel bawah**: batang biru adalah rata-rata curah hujan harian (sumbu kiri), "
        "garis hijau tua adalah NDVI atau tingkat kehijauan vegetasi (sumbu kanan).\n\n"
        "**Temuan pada pilihan ini**\n\n" + "\n".join(temuan)
    )
