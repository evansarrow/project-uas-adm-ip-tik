from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


# -----------------------------------------------------------------------------
# Arah visual
# -----------------------------------------------------------------------------
# Design Read: dashboard analisis akademik untuk mahasiswa dan dosen.
# Bahasa visual mengambil palet dan kontras tipografi dari referensi UI:
# warm paper (#f2f2ef), ink (#141314), dan forest green (#33452d).
# ENERGY 2 / RHYTHM 2 / MOTION 1.
# Warna hangat menjaga dashboard terasa editorial; hijau menandai fokus model;
# serif dipakai hanya untuk angka besar agar hierarki data terasa jelas.
# Tata letak mengikuti alur kerja analisis, bukan pola landing page generik.
# Gerak dibatasi pada hover/focus karena dashboard lebih mengutamakan pembacaan.

NAMA_FITUR = ["Akses", "Penggunaan", "Keahlian"]
KOLOM_RENAME = {
    "Unit_Wilayah_Publikasi": "Wilayah",
    "Akses_Infrastruktur_TIK_2024": "Akses",
    "Penggunaan_TIK_2024": "Penggunaan",
    "Keahlian_TIK_2024": "Keahlian",
}

PALET_WILAYAH = [
    "#33452d",
    "#9a6747",
    "#657d78",
    "#b28c43",
    "#625f58",
    "#8b916c",
]
# Hue cluster dibedakan agar kategori tetap terbaca saat dibandingkan,
# bukan untuk menambah ornamen pada dashboard.

st.set_page_config(
    page_title="IP-TIK 2024 | Analisis Klaster",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------------------------------------------------
# Tema dan komponen visual
# -----------------------------------------------------------------------------
def muat_css(mode_gelap: bool) -> None:
    """Terapkan tema yang sama konsistennya pada seluruh komponen Streamlit."""
    if mode_gelap:
        warna = {
            "bg": "#151812",
            "surface": "#1d211a",
            "surface_alt": "#272d24",
            "ink": "#f0f0e8",
            "muted": "#b6bbad",
            "line": "rgba(232, 237, 224, 0.15)",
            "accent": "#b6c99e",
            "accent_soft": "#303b2d",
            "input": "#252b22",
            "chart_grid": "rgba(232, 237, 224, 0.12)",
        }
    else:
        warna = {
            "bg": "#f2f2ef",
            "surface": "#fafaf8",
            "surface_alt": "#e8e8e4",
            "ink": "#141314",
            "muted": "#5e6059",
            "line": "rgba(20, 19, 20, 0.13)",
            "accent": "#33452d",
            "accent_soft": "#e2e7de",
            "input": "#ffffff",
            "chart_grid": "rgba(20, 19, 20, 0.10)",
        }

    st.markdown(
        f"""
        <style>
        :root {{
            --paper: {warna['bg']};
            --surface: {warna['surface']};
            --surface-alt: {warna['surface_alt']};
            --ink: {warna['ink']};
            --muted: {warna['muted']};
            --line: {warna['line']};
            --accent: {warna['accent']};
            --accent-soft: {warna['accent_soft']};
            --field: {warna['input']};
            --chart-grid: {warna['chart_grid']};
            --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            --display: Georgia, "Times New Roman", serif;
        }}

        html, body, [class*="css"] {{
            font-family: var(--sans);
            color: var(--ink);
        }}
        .stApp {{
            background: var(--paper);
            color: var(--ink);
        }}
        [data-testid="stHeader"] {{
            background: var(--paper);
        }}
        [data-testid="stToolbar"] {{
            right: 1.2rem;
        }}
        .main .block-container {{
            max-width: 1480px;
            padding: 2.4rem clamp(1rem, 3vw, 3rem) 3.5rem;
        }}
        [data-testid="stSidebar"] {{
            background: var(--surface);
            border-right: 1px solid var(--line);
        }}
        [data-testid="stSidebar"] > div:first-child {{
            padding-top: 1.5rem;
        }}
        [data-testid="stSidebar"] * {{
            color: var(--ink);
        }}
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{
            color: var(--muted);
        }}
        h1, h2, h3, h4 {{
            color: var(--ink) !important;
            letter-spacing: -0.035em;
        }}
        h1 {{
            font-family: var(--display) !important;
            font-size: clamp(2rem, 4vw, 3.2rem) !important;
            font-weight: 400 !important;
            line-height: 1.05 !important;
        }}
        h2 {{
            font-size: clamp(1.35rem, 2.2vw, 1.8rem) !important;
            font-weight: 600 !important;
        }}
        h3 {{
            font-size: 1.12rem !important;
            font-weight: 600 !important;
        }}
        p, li, label, [data-testid="stCaptionContainer"] {{
            color: var(--muted);
        }}
        [data-testid="stCaptionContainer"] p {{
            color: var(--muted);
            line-height: 1.55;
        }}
        hr {{
            border-color: var(--line);
        }}

        /* Ruang di sekitar judul memberi jeda sebelum pembaca masuk ke angka. */
        .page-heading {{
            position: relative;
            padding: 0.25rem 0 1.5rem;
            margin-bottom: 1.4rem;
            border-bottom: 1px solid var(--line);
        }}
        .page-heading::after {{
            content: "";
            display: block;
            width: 4.5rem;
            height: 3px;
            margin-top: 1.35rem;
            background: var(--accent);
        }}
        .page-heading .eyebrow {{
            margin: 0 0 0.8rem;
            color: var(--accent);
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
        }}
        .page-heading h1 {{
            margin: 0;
            max-width: 900px;
            color: var(--ink);
            font-family: var(--display);
            font-size: clamp(2.1rem, 4.2vw, 3.55rem);
            font-weight: 400;
            letter-spacing: -0.045em;
            line-height: 1.04;
        }}
        .page-heading .summary {{
            max-width: 790px;
            margin: 0.9rem 0 0;
            color: var(--muted);
            font-size: 1rem;
            line-height: 1.65;
        }}
        .page-heading .byline {{
            margin: 1rem 0 0;
            color: var(--muted);
            font-size: 0.78rem;
            line-height: 1.6;
        }}

        /* Satu strip merangkum cakupan data tanpa membuat kartu bertingkat. */
        .overview-strip {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            margin: 1.1rem 0 2rem;
            padding: 1.2rem 0;
            background: var(--surface);
            border-top: 1px solid var(--line);
            border-bottom: 1px solid var(--line);
        }}
        .overview-item {{
            min-width: 0;
            padding: 0.3rem 1.35rem;
            border-right: 1px solid var(--line);
        }}
        .overview-item:first-child {{ padding-left: 1rem; }}
        .overview-item:last-child {{ border-right: 0; }}
        .overview-value {{
            display: block;
            color: var(--ink);
            font-family: var(--display);
            font-size: clamp(1.65rem, 2.8vw, 2.35rem);
            font-variant-numeric: tabular-nums;
            line-height: 1.05;
        }}
        .overview-label {{
            display: block;
            margin-top: 0.42rem;
            color: var(--muted);
            font-size: 0.78rem;
            line-height: 1.35;
        }}

        .section-kicker {{
            margin: 0 0 0.45rem;
            color: var(--accent);
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }}
        .note-panel {{
            padding: 1rem 1.15rem;
            background: var(--surface-alt);
            border-left: 3px solid var(--accent);
            border-radius: 0 5px 5px 0;
            color: var(--ink);
            font-size: 0.9rem;
            line-height: 1.6;
        }}
        .source-line {{
            margin-top: 1.25rem;
            padding-top: 0.8rem;
            border-top: 1px solid var(--line);
            color: var(--muted);
            font-size: 0.78rem;
            line-height: 1.55;
        }}
        .source-line a {{
            color: var(--accent);
            text-decoration-thickness: 1px;
            text-underline-offset: 3px;
        }}

        [data-testid="stMetric"] {{
            min-height: 112px;
            padding: 1rem 1.1rem;
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 5px;
        }}
        [data-testid="stMetricLabel"] {{
            color: var(--muted) !important;
            font-size: 0.78rem !important;
        }}
        [data-testid="stMetricValue"] {{
            color: var(--ink) !important;
            font-family: var(--display);
            font-size: 1.8rem !important;
            font-variant-numeric: tabular-nums;
        }}
        [data-testid="stMetricDelta"] {{ font-size: 0.74rem; }}

        .stTabs [data-baseweb="tab-list"] {{
            gap: 1.5rem;
            background: transparent;
            border-bottom: 1px solid var(--line);
        }}
        .stTabs [data-baseweb="tab"] {{
            min-height: 3.1rem;
            padding: 0.55rem 0.1rem;
            color: var(--muted);
            background: transparent;
            border-radius: 0;
            font-weight: 600;
        }}
        .stTabs [aria-selected="true"] {{
            color: var(--accent) !important;
            border-bottom: 2px solid var(--accent) !important;
        }}
        .stTabs [data-baseweb="tab-highlight"] {{ background: var(--accent); }}
        .stTabs [data-baseweb="tab-border"] {{ background: var(--line); }}

        .stButton > button, .stDownloadButton > button {{
            min-height: 2.75rem;
            padding: 0.55rem 1rem;
            color: var(--surface) !important;
            background: var(--accent) !important;
            border: 1px solid var(--accent) !important;
            border-radius: 4px !important;
            font-weight: 600;
            transition: background 140ms ease, transform 140ms ease;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            filter: brightness(1.08);
            transform: translateY(-1px);
        }}
        .stButton > button:active, .stDownloadButton > button:active {{
            filter: brightness(0.94);
            transform: translateY(0);
        }}
        .stButton > button, .stDownloadButton > button,
        .stTabs [data-baseweb="tab"], [data-baseweb="select"],
        [data-testid="stSlider"] [role="slider"],
        [data-testid="stToggle"] label {{
            cursor: pointer;
        }}
        button:disabled {{
            cursor: not-allowed !important;
            opacity: 0.55;
        }}
        .stButton > button:focus-visible, .stDownloadButton > button:focus-visible,
        input:focus-visible, button:focus-visible, [tabindex="0"]:focus-visible {{
            outline: 2px solid var(--accent) !important;
            outline-offset: 3px !important;
        }}
        [data-baseweb="select"] > div, [data-baseweb="input"] > div {{
            background: var(--field);
            border-color: var(--line);
            border-radius: 4px;
        }}
        [data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {{
            border-color: var(--accent);
        }}
        [data-testid="stDataFrame"], [data-testid="stTable"] {{
            border: 1px solid var(--line);
            border-radius: 4px;
            overflow: hidden;
        }}
        [data-testid="stPlotlyChart"] {{
            padding: 0.35rem 0;
        }}
        [data-testid="stAlert"] {{
            border-radius: 4px;
        }}
        a {{ color: var(--accent); }}
        a:hover {{ color: var(--ink); }}

        @media (max-width: 850px) {{
            .main .block-container {{
                padding: 1.7rem 1rem 2.5rem;
            }}
            .overview-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
            .overview-item {{ padding: 0.85rem 1rem; }}
            .overview-item:nth-child(2) {{ border-right: 0; }}
            .overview-item:nth-child(-n+2) {{ border-bottom: 1px solid var(--line); }}
            .stTabs [data-baseweb="tab-list"] {{ gap: 0.9rem; overflow-x: auto; }}
        }}
        @media (max-width: 480px) {{
            .page-heading .summary {{ font-size: 0.92rem; }}
            .overview-item {{ padding: 0.8rem 0.7rem; }}
            .overview-label {{ font-size: 0.73rem; }}
            .stTabs [data-baseweb="tab"] {{ font-size: 0.82rem; }}
        }}
        @media (prefers-reduced-motion: reduce) {{
            *, *::before, *::after {{
                scroll-behavior: auto !important;
                animation-duration: 0.01ms !important;
                transition-duration: 0.01ms !important;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_angka(nilai: float, digit: int = 2) -> str:
    """Format angka dengan pemisah desimal Indonesia."""
    if pd.isna(nilai):
        return "N/A"
    return f"{nilai:,.{digit}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def gaya_grafik(fig, mode_gelap: bool, tinggi: int = 420):
    """Samakan warna grafik dengan tema aktif tanpa mengubah skala datanya."""
    if mode_gelap:
        paper = "#1d211a"
        ink = "#f0f0e8"
        muted = "#b6bbad"
        grid = "rgba(232, 237, 224, 0.12)"
        hover_bg = "#272d24"
    else:
        paper = "#fafaf8"
        ink = "#141314"
        muted = "#5e6059"
        grid = "rgba(20, 19, 20, 0.10)"
        hover_bg = "#ffffff"

    fig.update_layout(
        height=tinggi,
        paper_bgcolor=paper,
        plot_bgcolor=paper,
        font={"family": "-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif", "color": ink, "size": 12},
        margin={"l": 16, "r": 18, "t": 24, "b": 20},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        hoverlabel={"bgcolor": hover_bg, "font_color": ink},
    )
    fig.update_xaxes(gridcolor=grid, zerolinecolor=grid, tickfont={"color": muted})
    fig.update_yaxes(gridcolor=grid, zerolinecolor=grid, tickfont={"color": muted})
    return fig


def gaya_tabel(dataframe: pd.DataFrame, mode_gelap: bool):
    """Warnai sel dan header agar tabel ikut berubah bersama tema aplikasi."""
    if mode_gelap:
        surface = "#1d211a"
        ink = "#f0f0e8"
        header = "#30382c"
        border = "#41483c"
    else:
        surface = "#fafaf8"
        ink = "#141314"
        header = "#e8e8e4"
        border = "#d5d6cf"

    return (
        dataframe.style
        .set_properties(**{"background-color": surface, "color": ink, "border-color": border})
        .set_table_styles(
            [
                {"selector": "th", "props": [("background-color", header), ("color", ink), ("border-color", border), ("font-weight", "600")]},
                {"selector": "td", "props": [("border-color", border)]},
            ],
            overwrite=False,
        )
    )


# -----------------------------------------------------------------------------
# Data dan perhitungan
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def muat_data() -> pd.DataFrame:
    lokasi = Path(__file__).resolve().parent / "Dataset_IPTIK_BPS_2024_Clustering.xlsx"
    if not lokasi.exists():
        raise FileNotFoundError(
            "Dataset_IPTIK_BPS_2024_Clustering.xlsx tidak ditemukan. "
            "Letakkan file dataset di folder yang sama dengan app.py."
        )

    data = pd.read_excel(lokasi, sheet_name="Data_Clustering")
    wajib = [
        "Kode_BPS",
        "Unit_Wilayah_Publikasi",
        "Akses_Infrastruktur_TIK_2024",
        "Penggunaan_TIK_2024",
        "Keahlian_TIK_2024",
    ]
    tidak_ada = [kolom for kolom in wajib if kolom not in data.columns]
    if tidak_ada:
        raise ValueError(f"Kolom dataset tidak lengkap: {', '.join(tidak_ada)}")

    data = data.rename(columns=KOLOM_RENAME)
    for kolom in NAMA_FITUR:
        data[kolom] = pd.to_numeric(data[kolom], errors="coerce")

    if data.empty:
        return data
    if data[["Wilayah"] + NAMA_FITUR].isna().any().any():
        raise ValueError("Ada nama wilayah atau nilai indeks yang kosong/bukan angka.")
    if not np.isfinite(data[NAMA_FITUR].to_numpy(dtype=float)).all():
        raise ValueError("Dataset memiliki nilai tak hingga yang tidak dapat dianalisis.")

    return data


def urutkan_cluster(label: np.ndarray, nilai: np.ndarray) -> np.ndarray:
    """Urutkan cluster berdasarkan rerata tiga indeks, tertinggi menjadi 1."""
    unik = sorted(
        [cluster for cluster in set(label) if cluster != -1],
        key=lambda cluster: -nilai[label == cluster].mean(),
    )
    pemetaan = {cluster: posisi + 1 for posisi, cluster in enumerate(unik)}
    return np.array([pemetaan.get(cluster, -1) for cluster in label])


def hitung_metrik(X: np.ndarray, label: np.ndarray) -> dict:
    """Hitung metrik validasi hanya saat jumlah cluster memenuhi syarat."""
    valid = label != -1
    label_valid = label[valid]
    jumlah_cluster = np.unique(label_valid).size
    jumlah_data = len(label_valid)

    hasil = {
        "Silhouette": np.nan,
        "Davies-Bouldin": np.nan,
        "Calinski-Harabasz": np.nan,
    }
    if 1 < jumlah_cluster < jumlah_data:
        try:
            hasil["Silhouette"] = silhouette_score(X[valid], label_valid)
            hasil["Davies-Bouldin"] = davies_bouldin_score(X[valid], label_valid)
            hasil["Calinski-Harabasz"] = calinski_harabasz_score(X[valid], label_valid)
        except ValueError:
            pass
    return hasil


@st.cache_data(show_spinner=False)
def hitung_model_gmm(
    nilai_fitur: np.ndarray,
    jumlah_cluster: int,
    tipe_kovarians: str,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Cache hasil GMM agar widget tidak memicu fit ulang tanpa perubahan parameter."""
    with threadpool_limits(limits=1):
        X = StandardScaler().fit_transform(nilai_fitur)
        model = GaussianMixture(
            n_components=jumlah_cluster,
            covariance_type=tipe_kovarians,
            n_init=50,
            random_state=42,
        ).fit(X)
        urutan = np.argsort(-model.means_.mean(axis=1))
        posterior = model.predict_proba(X)[:, urutan]
        bic = float(model.bic(X))
    return X, posterior, bic


@st.cache_data(show_spinner=False)
def hitung_label_pembanding(
    X: np.ndarray,
    jumlah_cluster: int,
    eps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cache metode pembanding berdasarkan fitur dan parameter aktif."""
    with threadpool_limits(limits=1):
        label_kmeans = KMeans(
            n_clusters=jumlah_cluster,
            n_init=50,
            random_state=42,
        ).fit_predict(X)
        label_ward = AgglomerativeClustering(n_clusters=jumlah_cluster).fit_predict(X)
        label_dbscan = DBSCAN(eps=eps, min_samples=3).fit_predict(X)
    return label_kmeans, label_ward, label_dbscan


@st.cache_data(show_spinner=False)
def hitung_pca(X: np.ndarray) -> np.ndarray:
    """Simpan proyeksi PCA karena fitur tidak berubah saat pengguna pindah tab."""
    with threadpool_limits(limits=1):
        return PCA(n_components=2).fit_transform(X)


def tampilkan_overview(data: pd.DataFrame) -> None:
    ringkasan = [
        (str(len(data)), "Unit wilayah pada dataset"),
        (format_angka(data["Akses"].mean()), "Rerata indeks akses"),
        (format_angka(data["Penggunaan"].mean()), "Rerata indeks penggunaan"),
        (format_angka(data["Keahlian"].mean()), "Rerata indeks keahlian"),
    ]
    isi = "".join(
        f'<div class="overview-item"><span class="overview-value">{angka}</span>'
        f'<span class="overview-label">{label}</span></div>'
        for angka, label in ringkasan
    )
    st.markdown(f'<div class="overview-strip">{isi}</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding:0.2rem 0 1.25rem; border-bottom:1px solid var(--line); margin-bottom:1.3rem;">
            <div style="font-family:Georgia,serif; font-size:1.5rem; color:var(--ink); line-height:1.1;">IP-TIK <span style="color:var(--accent);">/</span> 24</div>
            <div style="margin-top:0.4rem; color:var(--muted); font-size:0.75rem;">Laboratorium analisis klaster</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.subheader("Pengaturan model")
    jumlah_k = st.slider(
        "Jumlah cluster GMM",
        min_value=2,
        max_value=6,
        value=3,
        help="Menentukan jumlah komponen Gaussian yang dicari oleh model.",
    )
    tipe_kovarians = st.selectbox(
        "Struktur kovarians",
        options=["tied", "full", "diag", "spherical"],
        index=0,
        help="Tied memakai matriks kovarians bersama. Full memberi setiap cluster matriks kovarians tersendiri.",
    )
    eps_dbscan = st.slider(
        "Jarak eps DBSCAN",
        min_value=0.50,
        max_value=1.50,
        value=0.97,
        step=0.01,
        help="Jarak maksimum antartitik agar dapat dianggap bertetangga oleh DBSCAN.",
    )
    st.divider()
    mode_gelap = st.toggle("Mode gelap", value=False, help="Mengubah tampilan dashboard dan grafik.")
    st.markdown(
        "<div style='padding-top:0.8rem; color:var(--muted); font-size:0.75rem; line-height:1.55;'>"
        "Model utama: Gaussian Mixture Model. Metode pembanding: K-Means, Hierarchical Ward, dan DBSCAN."
        "</div>",
        unsafe_allow_html=True,
    )

muat_css(mode_gelap)


# -----------------------------------------------------------------------------
# Muat dataset dan jalankan model utama
# -----------------------------------------------------------------------------
try:
    with st.spinner("Membaca dataset dan menghitung model..."):
        data = muat_data()
except Exception as exc:
    st.error(f"Dataset tidak dapat dimuat. {exc}")
    st.stop()

if data.empty:
    st.warning("Dataset belum berisi data wilayah. Periksa kembali file sumber.")
    st.stop()

if len(data) < jumlah_k:
    st.error("Jumlah data lebih sedikit daripada jumlah cluster yang dipilih.")
    st.stop()

try:
    with st.spinner("Menyesuaikan Gaussian Mixture Model..."):
        X, posterior, bic_gmm = hitung_model_gmm(
            data[NAMA_FITUR].to_numpy(dtype=float),
            jumlah_k,
            tipe_kovarians,
        )
except Exception as exc:
    st.error(f"Model GMM tidak dapat dihitung dengan parameter saat ini. {exc}")
    st.stop()

hasil = data.copy()
hasil["Cluster"] = (posterior.argmax(axis=1) + 1).astype(str)
hasil["Ketidakpastian"] = 1 - posterior.max(axis=1)


# -----------------------------------------------------------------------------
# Header halaman
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="page-heading">
        <p class="eyebrow">Analisis data multivariat · Kelompok 4 · Kelas 2025C</p>
        <h1>Membaca struktur TIK<br>lintas wilayah</h1>
        <p class="summary">Pengelompokan 34 unit wilayah berdasarkan indeks akses infrastruktur,
        penggunaan, dan keahlian teknologi informasi dan komunikasi tahun 2024.</p>
        <p class="byline">Bintang Sentanu Prasetyo (25032014055) · Mochammad Rizal Roisul Haq (25032014014)
        · Evans Lordy Arrow Sarumaha (25032014046)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tampilkan_overview(data)

# Tab memakai tujuan yang benar-benar tersedia di aplikasi.
tab_ringkasan, tab_data, tab_posterior, tab_perbandingan = st.tabs(
    ["Ringkasan GMM", "Data wilayah", "Probabilitas", "Perbandingan metode"]
)


# -----------------------------------------------------------------------------
# Ringkasan hasil GMM
# -----------------------------------------------------------------------------
with tab_ringkasan:
    st.markdown('<p class="section-kicker">01 / Hasil pengelompokan</p>', unsafe_allow_html=True)
    st.subheader("Peta klaster dalam dua dimensi")
    st.caption(
        "Posisi titik merupakan proyeksi PCA dari tiga indeks yang telah distandardisasi. "
        "Warna menunjukkan kelompok hasil GMM, bukan urutan geografis."
    )

    koordinat_pca = hitung_pca(X)
    plot_pca = hasil.copy()
    plot_pca["Komponen 1"] = koordinat_pca[:, 0]
    plot_pca["Komponen 2"] = koordinat_pca[:, 1]
    urutan_label = [str(i) for i in range(1, jumlah_k + 1)]
    fig_pca = px.scatter(
        plot_pca,
        x="Komponen 1",
        y="Komponen 2",
        color="Cluster",
        category_orders={"Cluster": urutan_label},
        color_discrete_sequence=PALET_WILAYAH,
        hover_name="Wilayah",
        hover_data={
            "Akses": ":.2f",
            "Penggunaan": ":.2f",
            "Keahlian": ":.2f",
            "Komponen 1": False,
            "Komponen 2": False,
        },
    )
    fig_pca.update_traces(marker={"size": 10, "opacity": 0.88, "line": {"width": 0.8, "color": "#fafaf8"}})
    fig_pca.update_layout(legend_title_text="Cluster")
    st.plotly_chart(gaya_grafik(fig_pca, mode_gelap, 455), use_container_width=True)

    profil = hasil.groupby("Cluster", sort=True)[NAMA_FITUR].mean().round(3)
    jumlah_anggota = hasil.groupby("Cluster", sort=True).size()
    profil.insert(0, "Jumlah wilayah", jumlah_anggota)

    kiri, kanan = st.columns([1.05, 0.95], gap="large")
    with kiri:
        st.subheader("Profil rata-rata cluster")
        st.caption("Nilai ditampilkan pada skala indeks asli, bukan skor standardisasi.")
        st.dataframe(gaya_tabel(profil, mode_gelap), use_container_width=True)
    with kanan:
        st.subheader("Ukuran setiap cluster")
        distribusi = hasil["Cluster"].value_counts().sort_index().rename_axis("Cluster").reset_index(name="Jumlah wilayah")
        fig_jumlah = px.bar(
            distribusi,
            x="Cluster",
            y="Jumlah wilayah",
            color="Cluster",
            category_orders={"Cluster": urutan_label},
            color_discrete_sequence=PALET_WILAYAH,
            text="Jumlah wilayah",
        )
        fig_jumlah.update_traces(textposition="outside", cliponaxis=False)
        fig_jumlah.update_layout(showlegend=False, yaxis_title="Jumlah wilayah", xaxis_title="")
        st.plotly_chart(gaya_grafik(fig_jumlah, mode_gelap, 300), use_container_width=True)

    st.markdown('<p class="section-kicker">02 / Evaluasi model</p>', unsafe_allow_html=True)
    metrik_gmm = hitung_metrik(X, hasil["Cluster"].astype(int).to_numpy())
    metrik_gmm["BIC"] = bic_gmm
    definisi_metrik = [
        ("Silhouette", "Lebih tinggi menunjukkan pemisahan cluster yang lebih baik."),
        ("Davies-Bouldin", "Lebih rendah menunjukkan cluster yang lebih kompak dan terpisah."),
        ("Calinski-Harabasz", "Lebih tinggi menunjukkan rasio variasi antar dan dalam cluster yang lebih besar."),
        ("BIC", "Dipakai untuk membandingkan kecocokan model GMM; nilai lebih rendah lebih baik."),
    ]
    kolom_metrik = st.columns(4, gap="small")
    for kolom, (nama, penjelasan) in zip(kolom_metrik, definisi_metrik):
        nilai = metrik_gmm[nama]
        teks = format_angka(nilai, 3 if nama != "BIC" else 2) if pd.notna(nilai) else "N/A"
        with kolom:
            st.metric(nama, teks, help=penjelasan)

    st.markdown(
        '<div class="note-panel">Metrik validasi menjelaskan karakteristik pemisahan berdasarkan data dan asumsi model. '
        'Nilai tersebut tidak membuktikan bahwa pembagian cluster merupakan kategori yang mutlak atau kausal.</div>',
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Data wilayah
# -----------------------------------------------------------------------------
with tab_data:
    st.markdown('<p class="section-kicker">03 / Dataset</p>', unsafe_allow_html=True)
    st.subheader("Indeks TIK per wilayah")
    st.caption("Nilai pada tabel mengikuti dataset yang digunakan dalam analisis. Pilih kolom untuk mengurutkan data.")

    kolom_tampil = [kolom for kolom in ["Kode_BPS", "Wilayah"] + NAMA_FITUR if kolom in data.columns]
    tabel_data = data[kolom_tampil].rename(columns={"Kode_BPS": "Kode BPS"})
    st.dataframe(
        gaya_tabel(tabel_data, mode_gelap),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Kode BPS": st.column_config.NumberColumn("Kode BPS", format="%d"),
            "Akses": st.column_config.NumberColumn("Akses", format="%.2f"),
            "Penggunaan": st.column_config.NumberColumn("Penggunaan", format="%.2f"),
            "Keahlian": st.column_config.NumberColumn("Keahlian", format="%.2f"),
        },
    )

    csv_data = tabel_data.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Unduh tabel data (CSV)",
        data=csv_data,
        file_name="data_iptik_2024.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Sebaran tiga dimensi indeks")
    data_panjang = data.melt(
        id_vars="Wilayah",
        value_vars=NAMA_FITUR,
        var_name="Dimensi indeks",
        value_name="Nilai indeks",
    )
    fig_box = px.box(
        data_panjang,
        x="Dimensi indeks",
        y="Nilai indeks",
        points="all",
        hover_name="Wilayah",
        color="Dimensi indeks",
        color_discrete_sequence=["#33452d", "#9a6747", "#657d78"],
    )
    fig_box.update_layout(showlegend=False, xaxis_title="", yaxis_title="Nilai indeks")
    st.plotly_chart(gaya_grafik(fig_box, mode_gelap, 390), use_container_width=True)

    url_sumber = str(data["Sumber_URL"].dropna().iloc[0]) if "Sumber_URL" in data.columns and data["Sumber_URL"].notna().any() else ""
    if url_sumber.startswith("https://"):
        st.markdown(
            f'<div class="source-line">Sumber pada file dataset: <a href="{url_sumber}" target="_blank" rel="noopener noreferrer">Publikasi BPS terkait ICT Development Index 2024</a>.</div>',
            unsafe_allow_html=True,
        )


# -----------------------------------------------------------------------------
# Probabilitas posterior
# -----------------------------------------------------------------------------
with tab_posterior:
    st.markdown('<p class="section-kicker">04 / Tingkat keyakinan model</p>', unsafe_allow_html=True)
    st.subheader("Probabilitas posterior per wilayah")
    st.caption(
        "Setiap batang menunjukkan probabilitas satu wilayah untuk masuk ke masing-masing cluster "
        "menurut model GMM yang sedang dipilih."
    )

    wilayah_pilihan = st.selectbox(
        "Pilih wilayah",
        options=data["Wilayah"].tolist(),
        index=0,
        key="wilayah_posterior",
    )
    indeks_wilayah = data.index[data["Wilayah"] == wilayah_pilihan][0]
    nilai_posterior = posterior[indeks_wilayah]
    data_posterior = pd.DataFrame(
        {
            "Cluster": [f"Cluster {i}" for i in range(1, jumlah_k + 1)],
            "Probabilitas": nilai_posterior,
        }
    )

    fig_posterior = px.bar(
        data_posterior,
        x="Cluster",
        y="Probabilitas",
        color="Cluster",
        category_orders={"Cluster": [f"Cluster {i}" for i in range(1, jumlah_k + 1)]},
        color_discrete_sequence=PALET_WILAYAH,
        text=data_posterior["Probabilitas"].map(lambda nilai: f"{nilai:.1%}"),
    )
    fig_posterior.update_traces(textposition="outside", cliponaxis=False)
    fig_posterior.update_layout(
        showlegend=False,
        yaxis={"range": [0, 1.12], "tickformat": ".0%", "title": "Probabilitas posterior"},
        xaxis_title="",
    )
    st.plotly_chart(gaya_grafik(fig_posterior, mode_gelap, 390), use_container_width=True)

    cluster_terpilih = int(hasil.loc[indeks_wilayah, "Cluster"])
    ketidakpastian = float(hasil.loc[indeks_wilayah, "Ketidakpastian"])
    metrik_kiri, metrik_tengah, metrik_kanan = st.columns(3, gap="small")
    with metrik_kiri:
        st.metric("Cluster hasil", f"Cluster {cluster_terpilih}")
    with metrik_tengah:
        st.metric("Probabilitas tertinggi", f"{nilai_posterior.max():.1%}")
    with metrik_kanan:
        st.metric("Ketidakpastian", f"{ketidakpastian:.1%}")

    st.markdown(
        '<div class="note-panel">Probabilitas posterior yang mendekati 1 menunjukkan bahwa model lebih yakin '
        'terhadap penempatan wilayah tersebut berdasarkan asumsi GMM. Hal ini bukan bukti bahwa cluster pasti benar.</div>',
        unsafe_allow_html=True,
    )

    st.divider()
    st.subheader("Seluruh wilayah berdasarkan ketidakpastian")
    tabel_posterior = hasil[["Wilayah", "Cluster", "Ketidakpastian"]].copy()
    for j in range(jumlah_k):
        tabel_posterior[f"P Cluster {j + 1}"] = posterior[:, j]
    tabel_posterior = tabel_posterior.sort_values("Ketidakpastian", ascending=False)
    st.dataframe(
        gaya_tabel(tabel_posterior, mode_gelap),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Ketidakpastian": st.column_config.NumberColumn(format="%.1%"),
            **{
                f"P Cluster {j + 1}": st.column_config.NumberColumn(format="%.1%")
                for j in range(jumlah_k)
            },
        },
    )


# -----------------------------------------------------------------------------
# Perbandingan metode clustering
# -----------------------------------------------------------------------------
with tab_perbandingan:
    st.markdown('<p class="section-kicker">05 / Uji pembanding</p>', unsafe_allow_html=True)
    st.subheader("Perbandingan metode clustering")
    st.caption(
        "Seluruh metode memakai tiga fitur yang sama dan data yang telah distandardisasi. "
        "Nomor cluster pada tabel anggota diurutkan menurut rerata indeks agar lebih mudah dibaca."
    )

    try:
        label_kmeans, label_ward, label_dbscan = hitung_label_pembanding(
            X,
            jumlah_k,
            eps_dbscan,
        )
        label_metode = {
            "GMM": hasil["Cluster"].astype(int).to_numpy(),
            "K-Means": label_kmeans,
            "Hierarchical (Ward)": label_ward,
            "DBSCAN": label_dbscan,
        }
    except Exception as exc:
        st.error(f"Perbandingan metode tidak dapat dihitung. {exc}")
        st.stop()

    baris_metrik = []
    tabel_anggota = data[["Wilayah"]].copy()
    nilai_asli = data[NAMA_FITUR].to_numpy(dtype=float)

    for nama_metode, label_asli in label_metode.items():
        tabel_anggota[nama_metode] = urutkan_cluster(label_asli, nilai_asli)
        jumlah_noise = int(np.sum(label_asli == -1))
        jumlah_cluster = len(set(label_asli) - {-1})
        metrik = hitung_metrik(X, label_asli)
        baris_metrik.append(
            {
                "Metode": nama_metode,
                "Jumlah cluster": jumlah_cluster,
                "Noise": jumlah_noise,
                "Silhouette": metrik["Silhouette"],
                "Davies-Bouldin": metrik["Davies-Bouldin"],
                "Calinski-Harabasz": metrik["Calinski-Harabasz"],
            }
        )

    hasil_perbandingan = pd.DataFrame(baris_metrik)
    kiri, kanan = st.columns([1.35, 0.85], gap="large")
    with kiri:
        st.subheader("Metrik validasi")
        st.dataframe(
            gaya_tabel(hasil_perbandingan, mode_gelap),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Silhouette": st.column_config.NumberColumn(format="%.3f"),
                "Davies-Bouldin": st.column_config.NumberColumn(format="%.3f"),
                "Calinski-Harabasz": st.column_config.NumberColumn(format="%.2f"),
            },
        )
    with kanan:
        st.subheader("Cara membaca")
        st.markdown(
            """
            **Silhouette**

            Nilai lebih tinggi umumnya menunjukkan pemisahan cluster lebih baik.

            **Davies-Bouldin**

            Nilai lebih rendah umumnya menunjukkan cluster lebih kompak dan terpisah.

            **Calinski-Harabasz**

            Nilai lebih tinggi menunjukkan rasio variasi antar dan dalam cluster lebih besar.
            """
        )
    st.caption("DBSCAN dapat menghasilkan noise. Baris noise diberi kode -1 dan tidak dihitung dalam metrik validasi.")

    st.divider()
    st.subheader("Keanggotaan wilayah pada tiap metode")
    st.dataframe(gaya_tabel(tabel_anggota, mode_gelap), use_container_width=True, hide_index=True)
    csv_anggota = tabel_anggota.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Unduh hasil keanggotaan (CSV)",
        data=csv_anggota,
        file_name="perbandingan_cluster_iptik_2024.csv",
        mime="text/csv",
    )


# -----------------------------------------------------------------------------
# Catatan kaki
# -----------------------------------------------------------------------------
st.markdown(
    '<div class="source-line">Analisis dibuat untuk Project UAS Analisis Data Multivariat. '
    'Pengolahan menggunakan Python, scikit-learn, pandas, dan Plotly. Interpretasi hasil tetap perlu '
    'memperhatikan cakupan dan definisi indeks pada sumber data.</div>',
    unsafe_allow_html=True,
)
