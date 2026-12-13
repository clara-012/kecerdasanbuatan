"""SuaraKelas - Analisis Sentimen Ulasan Pembelajaran (Streamlit).

Tugas Pertemuan 12: Deployment, UI/UX Streamlit, dan Optimasi Performa.
"""
import html
import json
import re
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Konfigurasi halaman
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
ASSETS_DIR = BASE_DIR / "assets"
MODEL_PATH = BASE_DIR / "model" / "model_sentimen.joblib"
METRIK_PATH = BASE_DIR / "model" / "metrik.json"
DATA_PATH = BASE_DIR / "data" / "dataset_ulasan.csv"

st.set_page_config(
    page_title="SuaraKelas - Analisis Sentimen Ulasan Pembelajaran",
    page_icon=str(ASSETS_DIR / "favicon.png"),
    layout="wide",
    initial_sidebar_state="expanded",
)

KELAS = ["Negatif", "Netral", "Positif"]
WARNA = {"Negatif": "#f43f5e", "Netral": "#f59e0b", "Positif": "#10b981"}
RGB = {"Negatif": (244, 63, 94), "Netral": (245, 158, 11), "Positif": (16, 185, 129)}
TOKEN = re.compile(r"(?u)\b\w+\b")
MAKS_KARAKTER = 600
MAKS_BARIS_MASSAL = 2000

CONTOH = [
    "Penjelasan guru sangat jelas dan saya jadi paham materinya.",
    "Aplikasi belajarnya sering error dan lambat, bikin kesal.",
    "Materi minggu ini biasa saja, tidak ada yang istimewa.",
    "Tugas terlalu banyak dan melelahkan, tetapi video pembelajarannya bagus dan menarik.",
    "Diskusi kelas tidak membosankan sama sekali, saya suka.",
    "Jadwal pelajaran berantakan dan tidak jelas.",
]

ARTI = {
    "Positif": (
        "Ulasan menunjukkan pengalaman belajar yang baik.",
        "Catat hal yang dipuji sebagai praktik baik dan pertahankan atau bagikan ke kelas lain.",
    ),
    "Netral": (
        "Ulasan bernada datar atau memuat pujian dan keluhan sekaligus.",
        "Gali lebih dalam dengan pertanyaan lanjutan agar penyebab ketidakpuasan atau kepuasan terlihat jelas.",
    ),
    "Negatif": (
        "Ulasan menandakan adanya kendala dalam pembelajaran.",
        "Periksa kata-kata penyebabnya (misalnya materi, jaringan, atau tugas), lalu tindak lanjuti bersama siswa.",
    ),
}

# ----------------------------------------------------------------------------
# Gaya kustom: tema gelap, kartu, sorotan kata
# ----------------------------------------------------------------------------
st.logo(str(ASSETS_DIR / "logo.svg"), icon_image=str(ASSETS_DIR / "favicon.png"), size="large")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Sora:wght@600;700;800&display=swap');
html, body, .stApp, .stApp p, .stApp label, .stApp li, .stApp input, .stApp textarea, .stApp button,
.stApp [data-baseweb="tab"], .stApp [data-testid="stMetricLabel"] { font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .tb-name, .res-val { font-family: 'Sora', 'Plus Jakarta Sans', sans-serif; }
.stApp [data-testid="stIconMaterial"], .stApp .material-icons, .stApp span[class*="material"] {
  font-family: 'Material Symbols Rounded', 'Material Symbols Outlined' !important; }
.stApp { background: radial-gradient(1200px 500px at 85% -10%, rgba(16,185,129,.12), transparent 60%), #0b1220; }
.block-container { padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1240px; }
#MainMenu, footer { visibility: hidden; }
.stApp h5 { font-size: 1.02rem; font-weight: 700; color: #e5edf8; margin: .2rem 0 .5rem 0; }

/* Top bar */
.topbar { display:flex; align-items:center; justify-content:space-between; gap:1rem; flex-wrap:wrap;
  padding: .9rem 1.2rem; border:1px solid #1f2d4a; border-radius:18px; background: linear-gradient(90deg,#0f1a2e,#0d1f2b);
  margin-bottom: 1.1rem; }
.tb-left { display:flex; align-items:center; gap:.85rem; }
.tb-name { font-size:1.35rem; font-weight:800; letter-spacing:-.02em; color:#e5edf8; line-height:1.1; }
.tb-name b { color:#34d399; font-weight:800; }
.tb-sub { color:#8ea0bf; font-size:.86rem; margin-top:.15rem; }
.chip { display:inline-block; border:1px solid #1f3a46; background:rgba(16,185,129,.10); color:#6ee7b7;
  border-radius:999px; padding:.2rem .75rem; font-size:.76rem; font-weight:600; margin-left:.35rem; }

/* Tabs bentuk pil */
.stTabs [data-baseweb="tab-list"] { gap:.4rem; background:#0f1a2e; border:1px solid #1f2d4a; border-radius:14px; padding:.3rem; width:fit-content; }
.stTabs [data-baseweb="tab"] { height:40px; padding:0 1rem; border-radius:10px; font-weight:600; color:#8ea0bf; }
.stTabs [aria-selected="true"] { background: rgba(16,185,129,.16); color:#34d399; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }

/* Metric & kartu */
[data-testid="stMetric"] { background:#0f1a2e; border:1px solid #1f2d4a; border-radius:16px; padding:.9rem 1.1rem; }
[data-testid="stMetricLabel"] p { color:#8ea0bf; font-size:.82rem; }
[data-testid="stMetricValue"] { font-weight:700; }
.panel { background:#0f1a2e; border:1px solid #1f2d4a; border-radius:18px; padding:1.1rem 1.25rem; }
.panel h4 { margin:.1rem 0 .4rem 0; font-size:1rem; color:#e5edf8; }
.panel p, .panel li { color:#9fb0cc; font-size:.92rem; line-height:1.6; }
.stepno { width:30px; height:30px; border-radius:50%; background:rgba(16,185,129,.16); color:#34d399; font-weight:700;
  display:flex; align-items:center; justify-content:center; margin-bottom:.5rem; }

/* Tombol */
.stButton > button, .stDownloadButton > button { border-radius:12px; font-weight:600; border:1px solid #24405a; transition: all .15s ease; }
.stButton > button[kind="primary"] { background: linear-gradient(135deg,#10b981,#0d9488); border:none; color:#04201c;
  box-shadow: 0 10px 24px -12px rgba(16,185,129,.7); }
.stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-1px); }
[data-testid="stSidebar"] { background:#0a101d; border-right:1px solid #1a2640; }
[data-testid="stAlert"] { border-radius:14px; }

/* Hasil */
.result { display:flex; align-items:center; gap:1rem; padding:1.1rem 1.25rem; border-radius:18px; border:1px solid; margin-bottom:.8rem; }
.res-Positif { background:rgba(16,185,129,.10); border-color:rgba(16,185,129,.45); }
.res-Netral  { background:rgba(245,158,11,.10); border-color:rgba(245,158,11,.45); }
.res-Negatif { background:rgba(244,63,94,.10);  border-color:rgba(244,63,94,.45); }
.res-lbl { color:#8ea0bf; font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; font-weight:600; }
.res-val { font-size:1.9rem; font-weight:800; line-height:1.1; }
.res-sub { color:#9fb0cc; font-size:.9rem; }
.bars { margin:.2rem 0 .6rem 0; }
.bar-row { display:flex; align-items:center; gap:.7rem; margin:.42rem 0; font-size:.88rem; color:#c7d3e8; }
.bar-row .n { width:62px; }
.bar-row .t { flex:1; height:10px; background:#1a2640; border-radius:99px; overflow:hidden; }
.bar-row .f { height:100%; border-radius:99px; }
.bar-row .p { width:54px; text-align:right; font-variant-numeric: tabular-nums; color:#e5edf8; font-weight:600; }
.sorot { background:#0c1527; border:1px solid #1f2d4a; border-radius:14px; padding:.9rem 1rem; line-height:2; font-size:1rem; color:#cbd7ee; }
.tok { padding:.12rem .3rem; border-radius:6px; color:#fff; }
.tok-lawan { border-bottom:2px dashed #64748b; padding-bottom:.05rem; }
.legend { color:#8ea0bf; font-size:.8rem; margin-top:.4rem; }
.foot { text-align:center; color:#5d6f91; font-size:.82rem; margin-top:2rem; }
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Pemuatan model & data (dengan caching)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model NLP...")
def muat_model():
    """Pipeline TF-IDF + Logistic Regression dimuat SEKALI per proses server."""
    t0 = time.perf_counter()
    model = joblib.load(MODEL_PATH)
    return model, time.perf_counter() - t0


def muat_model_tanpa_cache() -> float:
    """Hanya untuk pembanding waktu pada tab Model & Performa."""
    t0 = time.perf_counter()
    joblib.load(MODEL_PATH)
    return time.perf_counter() - t0


@st.cache_data(show_spinner="Memuat dataset referensi...")
def muat_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data
def muat_metrik() -> dict:
    with open(METRIK_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def kata_teratas(_model, n: int = 8) -> dict:
    """Fitur dengan bobot terbesar per kelas (hasil transformasi yang cukup berat, jadi di-cache)."""
    fn = _model.named_steps["tfidf"].get_feature_names_out()
    coef = _model.named_steps["clf"].coef_
    hasil = {}
    for i, k in enumerate(_model.classes_):
        idx = np.argsort(coef[i])[::-1][:n]
        hasil[k] = pd.Series(coef[i][idx], index=fn[idx])
    return hasil


@st.cache_data
def template_csv() -> bytes:
    return pd.DataFrame({"ulasan": CONTOH}).to_csv(index=False).encode("utf-8")


# ----------------------------------------------------------------------------
# Fungsi inti
# ----------------------------------------------------------------------------
def prediksi(model, daftar_teks):
    proba = model.predict_proba(daftar_teks)
    idx = proba.argmax(axis=1)
    return np.array(model.classes_)[idx], proba


def kata_dikenal(model, teks: str) -> int:
    vocab = model.named_steps["tfidf"].vocabulary_
    return sum(1 for t in TOKEN.findall(teks.lower()) if t in vocab)


def skor_token(model, teks: str, kelas: str) -> tuple[dict, pd.Series]:
    """Kontribusi tiap fitur (koefisien x bobot TF-IDF) terhadap kelas terprediksi.
    Mengembalikan skor per kata dan seri fitur teratas."""
    tfidf, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    X = tfidf.transform([teks]).tocoo()
    fn = tfidf.get_feature_names_out()
    coef = clf.coef_[list(clf.classes_).index(kelas)]
    fitur = {fn[j]: float(v * coef[j]) for j, v in zip(X.col, X.data)}
    per_kata: dict[str, float] = {}
    for f, c in fitur.items():
        bagian = f.split()
        for b in bagian:
            per_kata[b] = per_kata.get(b, 0.0) + c / len(bagian)
    return per_kata, pd.Series(fitur).sort_values(ascending=False)


def sorot_html(teks: str, skor: dict, kelas: str) -> str:
    maks = max([abs(v) for v in skor.values()] + [1e-9])
    r, g, b = RGB[kelas]
    keluar, pos = [], 0
    for m in TOKEN.finditer(teks):
        keluar.append(html.escape(teks[pos:m.start()]))
        tok = m.group(0)
        s = skor.get(tok.lower(), 0.0)
        aman = html.escape(tok)
        if s > 0:
            a = 0.25 + 0.65 * min(1.0, s / maks)
            keluar.append(f'<span class="tok" style="background:rgba({r},{g},{b},{a:.2f})">{aman}</span>')
        elif s < 0:
            keluar.append(f'<span class="tok-lawan">{aman}</span>')
        else:
            keluar.append(aman)
        pos = m.end()
    keluar.append(html.escape(teks[pos:]))
    return "".join(keluar)


def wajah(kelas: str, ukuran: int = 56) -> str:
    w = WARNA[kelas]
    mulut = {
        "Positif": '<path d="M19 38 Q32 50 45 38" stroke="#0b1220" stroke-width="4" fill="none" stroke-linecap="round"/>',
        "Netral": '<path d="M20 42 H44" stroke="#0b1220" stroke-width="4" fill="none" stroke-linecap="round"/>',
        "Negatif": '<path d="M19 46 Q32 34 45 46" stroke="#0b1220" stroke-width="4" fill="none" stroke-linecap="round"/>',
    }[kelas]
    return (f'<svg width="{ukuran}" height="{ukuran}" viewBox="0 0 64 64"><circle cx="32" cy="32" r="30" fill="{w}"/>'
            f'<circle cx="23" cy="26" r="4" fill="#0b1220"/><circle cx="41" cy="26" r="4" fill="#0b1220"/>{mulut}</svg>')


def persen(x: float) -> str:
    return f"{x * 100:.1f}".replace(".", ",") + "%"


def batang_html(kelas_list, proba_row) -> str:
    baris = []
    for k, p in zip(kelas_list, proba_row):
        baris.append(
            f'<div class="bar-row"><span class="n">{k}</span><div class="t"><div class="f" '
            f'style="width:{p * 100:.1f}%;background:{WARNA[k]}"></div></div><span class="p">{persen(p)}</span></div>'
        )
    return '<div class="bars">' + "".join(baris) + "</div>"


def baca_massal(sumber: str, teks_tempel: str, berkas):
    """Mengembalikan (DataFrame ulasan, daftar_peringatan, daftar_error)."""
    peringatan, error = [], []
    if sumber == "Tempel teks":
        baris = [b.strip() for b in teks_tempel.splitlines() if b.strip()]
        if not baris:
            error.append("Belum ada ulasan. Tempel minimal satu baris ulasan.")
            return None, peringatan, error
        df = pd.DataFrame({"ulasan": baris})
    else:
        if berkas is None:
            return None, peringatan, error
        if berkas.size > 5 * 1024 * 1024:
            error.append("Ukuran file maksimal 5 MB.")
            return None, peringatan, error
        try:
            df = pd.read_csv(berkas)
        except pd.errors.EmptyDataError:
            error.append("File CSV kosong.")
            return None, peringatan, error
        except pd.errors.ParserError:
            error.append("Format file tidak valid. Pastikan berkas adalah CSV yang dipisahkan koma.")
            return None, peringatan, error
        except UnicodeDecodeError:
            error.append("Encoding file tidak didukung. Simpan ulang sebagai CSV UTF-8.")
            return None, peringatan, error
        df.columns = [str(c).strip().lower() for c in df.columns]
        if "ulasan" not in df.columns:
            error.append("Kolom wajib `ulasan` tidak ditemukan. Gunakan template CSV yang tersedia.")
            return None, peringatan, error
        df = df[["ulasan"]]
    df["ulasan"] = df["ulasan"].astype("string").str.strip()
    kosong = int(df["ulasan"].isna().sum() + (df["ulasan"] == "").sum())
    df = df[df["ulasan"].notna() & (df["ulasan"] != "")].reset_index(drop=True)
    if kosong:
        peringatan.append(f"{kosong} baris kosong dilewati.")
    if df.empty:
        error.append("Tidak ada ulasan yang valid untuk dianalisis.")
        return None, peringatan, error
    if len(df) > MAKS_BARIS_MASSAL:
        peringatan.append(f"Hanya {MAKS_BARIS_MASSAL} ulasan pertama yang dianalisis (dari {len(df)}).")
        df = df.head(MAKS_BARIS_MASSAL)
    df["ulasan"] = df["ulasan"].astype(str)
    return df, peringatan, error


# ----------------------------------------------------------------------------
# Muat resource dengan penanganan kesalahan
# ----------------------------------------------------------------------------
try:
    model, waktu_muat_awal = muat_model()
    df_ref = muat_dataset()
    metrik = muat_metrik()
except FileNotFoundError as e:
    st.error(
        f"File yang dibutuhkan tidak ditemukan: `{Path(str(e.filename)).name}`. "
        "Jalankan `python generate_data.py` lalu `python train_model.py`, atau pastikan folder "
        "`model/` dan `data/` ikut di-commit ke repositori.",
        icon=":material/error:",
    )
    st.stop()
except Exception as e:  # noqa: BLE001
    st.error(f"Gagal memuat model: {e}", icon=":material/error:")
    st.stop()

# State sesi
st.session_state.setdefault("teks", "")
st.session_state.setdefault("hasil", None)
st.session_state.setdefault("riwayat", [])
st.session_state.setdefault("contoh", "— pilih contoh —")


def pakai_contoh():
    if st.session_state.contoh in CONTOH:
        st.session_state.teks = st.session_state.contoh


def bersihkan():
    st.session_state.teks = ""
    st.session_state.hasil = None
    st.session_state.contoh = "— pilih contoh —"


# ----------------------------------------------------------------------------
# Sidebar: pengaturan
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("##### :material/tune: Pengaturan Analisis")
    ambang = st.slider(
        "Ambang keyakinan (%)", 40, 90, 60, step=5,
        help="Jika keyakinan tertinggi di bawah ambang ini, hasil diberi peringatan 'kurang yakin'.",
    )
    n_kata = st.slider("Jumlah kata kunci ditampilkan", 3, 10, 6)
    st.selectbox(
        "Contoh ulasan", ["— pilih contoh —"] + CONTOH, key="contoh", on_change=pakai_contoh,
        help="Memilih contoh akan mengisi kotak ulasan secara otomatis.",
    )
    st.divider()
    st.markdown("##### :material/memory: Tentang Model")
    st.caption(
        f"TF-IDF + Logistic Regression\n\nAkurasi uji **{persen(metrik['akurasi'])}** "
        f"· {metrik['n_fitur']} fitur kata"
    )
    st.caption(":material/info: Prototipe edukasi. Dataset dibuat dari pola kalimat simulasi, bukan ulasan siswa sebenarnya.")

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown(
    """
<div class="topbar">
  <div class="tb-left">
    <svg width="46" height="46" viewBox="0 0 64 64"><defs><linearGradient id="gg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#34d399"/><stop offset="1" stop-color="#0d9488"/></linearGradient></defs>
      <rect x="2" y="2" width="60" height="60" rx="19" fill="url(#gg)"/>
      <path d="M14 19 Q14 13 20 13 H44 Q50 13 50 19 V35 Q50 41 44 41 H31 L21 51 V41 H20 Q14 41 14 35 Z" fill="#052e2b"/>
      <rect x="22" y="27" width="4" height="7" rx="2" fill="#6ee7b7"/><rect x="29" y="22" width="4" height="17" rx="2" fill="#6ee7b7"/>
      <rect x="36" y="25" width="4" height="11" rx="2" fill="#6ee7b7"/><rect x="43" y="28" width="4" height="5" rx="2" fill="#6ee7b7"/></svg>
    <div><div class="tb-name">Suara<b>Kelas</b></div>
    <div class="tb-sub">Analisis sentimen ulasan pembelajaran berbasis NLP</div></div>
  </div>
  <div><span class="chip">Streamlit</span><span class="chip">scikit-learn</span><span class="chip">Bahasa Indonesia</span></div>
</div>
""",
    unsafe_allow_html=True,
)

tab_analisis, tab_massal, tab_panduan, tab_model = st.tabs(
    [":material/edit_note: Analisis", ":material/stacked_bar_chart: Analisis Massal",
     ":material/menu_book: Panduan", ":material/neurology: Model & Performa"]
)

# ---- Tab 1: Analisis satu ulasan ---------------------------------------------
with tab_analisis:
    kiri, kanan = st.columns([1.1, 1], gap="large")
    with kiri:
        st.markdown("##### :material/edit_note: Tulis ulasan pembelajaran")
        st.text_area(
            "Ulasan", key="teks", height=170, max_chars=MAKS_KARAKTER, label_visibility="collapsed",
            placeholder="Contoh: Penjelasan guru sangat jelas dan saya jadi paham materinya.",
        )
        st.caption(f"{len(st.session_state.teks)}/{MAKS_KARAKTER} karakter")
        b1, b2, _ = st.columns([1.55, 1.2, 1])
        analisis = b1.button("Analisis Sentimen", type="primary", icon=":material/auto_awesome:")
        b2.button("Bersihkan", on_click=bersihkan, icon=":material/backspace:")

        if analisis:
            teks = st.session_state.teks.strip()
            if not teks:
                st.warning("Kotak ulasan masih kosong. Tulis ulasan terlebih dahulu.", icon=":material/warning:")
            elif len(TOKEN.findall(teks)) < 3:
                st.warning("Ulasan terlalu pendek. Tulis minimal 3 kata agar analisis bermakna.", icon=":material/warning:")
            elif kata_dikenal(model, teks) == 0:
                st.warning(
                    "Tidak ada kata yang dikenali model, sehingga hasil tidak dapat diandalkan. "
                    "Coba gunakan bahasa Indonesia sehari-hari seputar pembelajaran.",
                    icon=":material/help:",
                )
            else:
                try:
                    bar = st.progress(0, text="Menyiapkan teks...")
                    with st.spinner("Model sedang menganalisis..."):
                        bar.progress(35, text="Menjalankan inferensi...")
                        t0 = time.perf_counter()
                        label, proba = prediksi(model, [teks])
                        durasi = (time.perf_counter() - t0) * 1000
                        bar.progress(75, text="Menelusuri kata yang berpengaruh...")
                        per_kata, fitur = skor_token(model, teks, str(label[0]))
                        bar.progress(100, text="Selesai")
                    bar.empty()
                    st.session_state.hasil = {
                        "teks": teks, "label": str(label[0]), "proba": proba[0], "durasi": durasi,
                        "per_kata": per_kata, "fitur": fitur,
                    }
                    st.session_state.riwayat.insert(0, {
                        "Waktu": datetime.now().strftime("%H:%M:%S"), "Ulasan": teks,
                        "Sentimen": str(label[0]), "Keyakinan (%)": round(float(proba[0].max()) * 100, 1),
                    })
                except Exception as e:  # noqa: BLE001
                    st.error(f"Terjadi kesalahan saat analisis: {e}", icon=":material/error:")

        h = st.session_state.hasil
        if h:
            st.markdown("##### :material/highlight: Kata yang memengaruhi hasil")
            st.markdown(f'<div class="sorot">{sorot_html(h["teks"], h["per_kata"], h["label"])}</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="legend">Kata berwarna mendukung label <b style="color:{WARNA[h["label"]]}">{h["label"]}</b> '
                "(makin pekat makin kuat). Garis putus-putus = kata yang berlawanan dengan hasil.</div>",
                unsafe_allow_html=True,
            )

    with kanan:
        h = st.session_state.hasil
        if h is None:
            st.markdown(
                '<div class="panel"><h4>Hasil analisis akan tampil di sini</h4>'
                "<p>Tulis ulasan di sebelah kiri, atau pilih contoh dari sidebar, lalu klik <b>Analisis Sentimen</b>.</p></div>",
                unsafe_allow_html=True,
            )
        else:
            k = h["label"]
            yakin = float(h["proba"].max())
            st.markdown(
                f'<div class="result res-{k}">{wajah(k)}<div><div class="res-lbl">Sentimen terdeteksi</div>'
                f'<div class="res-val" style="color:{WARNA[k]}">{k}</div>'
                f'<div class="res-sub">Keyakinan {persen(yakin)} &middot; {h["durasi"]:.1f} ms</div></div></div>',
                unsafe_allow_html=True,
            )
            if yakin * 100 < ambang:
                st.warning(
                    f"Model kurang yakin (keyakinan {persen(yakin)} di bawah ambang {ambang}%). "
                    "Ulasan mungkin bernada campuran; tinjau secara manual.",
                    icon=":material/warning:",
                )
            elif k == "Positif":
                st.success("Ulasan bernada positif dengan keyakinan yang memadai.", icon=":material/check_circle:")
            elif k == "Netral":
                st.info("Ulasan bernada netral atau campuran.", icon=":material/info:")
            else:
                st.warning("Ulasan bernada negatif dan perlu perhatian pendidik.", icon=":material/flag:")

            st.markdown("##### :material/leaderboard: Distribusi probabilitas")
            st.markdown(batang_html(list(model.classes_), h["proba"]), unsafe_allow_html=True)

            kunci = h["fitur"].head(n_kata)
            if not kunci.empty:
                st.markdown(f"##### :material/key: {len(kunci)} kata kunci teratas")
                st.bar_chart(kunci.sort_values(), horizontal=True, color=WARNA[k], height=max(120, 34 * len(kunci)))

            arti, aksi = ARTI[k]
            st.markdown(
                f'<div class="panel"><h4>Arti hasil</h4><p>{arti}</p><h4>Tindak lanjut</h4><p>{aksi}</p></div>',
                unsafe_allow_html=True,
            )

    st.markdown("##### :material/history: Riwayat analisis sesi ini")
    if st.session_state.riwayat:
        st.dataframe(
            pd.DataFrame(st.session_state.riwayat), hide_index=True,
            column_config={"Keyakinan (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f")},
        )
        if st.button("Hapus riwayat", icon=":material/delete:"):
            st.session_state.riwayat = []
            st.rerun()
    else:
        st.caption("Riwayat masih kosong.")

# ---- Tab 2: Analisis massal ---------------------------------------------------
with tab_massal:
    st.markdown("##### :material/stacked_bar_chart: Analisis banyak ulasan sekaligus")
    sumber = st.radio("Sumber data", ["Tempel teks", "Unggah CSV"], horizontal=True, label_visibility="collapsed")
    teks_tempel, berkas = "", None
    if sumber == "Tempel teks":
        teks_tempel = st.text_area(
            "Satu ulasan per baris", height=160,
            placeholder="Materinya jelas dan menarik\nAplikasi sering error\nTugas minggu ini biasa saja",
        )
    else:
        c1, c2 = st.columns([3, 1])
        berkas = c1.file_uploader("Unggah file CSV (kolom wajib: ulasan)", type=["csv"])
        c2.download_button("Unduh template", template_csv(), file_name="template_ulasan.csv",
                           mime="text/csv", icon=":material/download:")
    jalan = st.button("Analisis Semua", type="primary", icon=":material/play_arrow:")

    if jalan or (sumber == "Unggah CSV" and berkas is not None):
        df_in, peringatan, error = baca_massal(sumber, teks_tempel, berkas)
        for w in peringatan:
            st.warning(w, icon=":material/warning:")
        for e in error:
            st.error(e, icon=":material/error:")
        if df_in is not None and not error:
            try:
                bar = st.progress(0, text="Memproses ulasan...")
                semua_label, semua_proba = [], []
                langkah = 200
                t0 = time.perf_counter()
                with st.spinner(f"Menganalisis {len(df_in)} ulasan..."):
                    for i in range(0, len(df_in), langkah):
                        l, p = prediksi(model, df_in["ulasan"].iloc[i:i + langkah].tolist())
                        semua_label.extend(l)
                        semua_proba.append(p)
                        bar.progress(min(100, int((i + langkah) / len(df_in) * 100)), text="Memproses ulasan...")
                total_ms = (time.perf_counter() - t0) * 1000
                bar.empty()
                proba_all = np.vstack(semua_proba)
                hasil = df_in.copy()
                hasil["sentimen"] = semua_label
                hasil["keyakinan_%"] = (proba_all.max(axis=1) * 100).round(1)
                hasil["perlu_tinjau"] = hasil["keyakinan_%"] < ambang

                hitung = hasil["sentimen"].value_counts().reindex(KELAS).fillna(0).astype(int)
                m = st.columns(4)
                m[0].metric("Total ulasan", len(hasil))
                for col, k in zip(m[1:], ["Positif", "Netral", "Negatif"]):
                    col.metric(k, f"{int(hitung[k])}  ({hitung[k] / len(hasil) * 100:.0f}%)")
                g1, g2 = st.columns([1, 2], gap="large")
                with g1:
                    st.markdown("##### :material/bar_chart: Sebaran sentimen")
                    st.markdown(batang_html(KELAS, (hitung / len(hasil)).values), unsafe_allow_html=True)
                    st.caption("Persentase ulasan per kelas sentimen.")
                with g2:
                    st.markdown("##### :material/table_rows: Detail hasil")
                    st.dataframe(
                        hasil, hide_index=True,
                        column_config={"keyakinan_%": st.column_config.ProgressColumn("Keyakinan (%)", min_value=0, max_value=100, format="%.1f")},
                    )
                st.caption(f"Selesai dalam {total_ms:.0f} ms. {int(hasil['perlu_tinjau'].sum())} ulasan di bawah ambang keyakinan {ambang}% (perlu ditinjau).")
                st.download_button("Unduh hasil analisis", hasil.to_csv(index=False).encode("utf-8"),
                                   file_name="hasil_sentimen.csv", mime="text/csv", icon=":material/download:")
            except Exception as e:  # noqa: BLE001
                st.error(f"Terjadi kesalahan tak terduga saat memproses data: {e}", icon=":material/error:")

# ---- Tab 3: Panduan -----------------------------------------------------------
with tab_panduan:
    st.markdown("##### :material/menu_book: Cara menggunakan SuaraKelas")
    c = st.columns(3, gap="medium")
    langkah = [
        ("1", "Tulis atau pilih ulasan", "Ketik ulasan pembelajaran pada tab <b>Analisis</b>, atau pilih contoh dari sidebar."),
        ("2", "Jalankan analisis", "Klik <b>Analisis Sentimen</b>. Model memberi label Positif, Netral, atau Negatif beserta keyakinannya."),
        ("3", "Baca penjelasannya", "Lihat kata yang disorot, kata kunci teratas, dan saran tindak lanjut untuk pendidik."),
    ]
    for col, (no, jd, tx) in zip(c, langkah):
        col.markdown(f'<div class="panel"><div class="stepno">{no}</div><h4>{jd}</h4><p>{tx}</p></div>', unsafe_allow_html=True)
    st.markdown("&nbsp;")
    d1, d2 = st.columns(2, gap="medium")
    d1.markdown(
        '<div class="panel"><h4>Analisis massal</h4><p>Gunakan tab <b>Analisis Massal</b> untuk menempelkan banyak ulasan '
        "(satu per baris) atau mengunggah CSV dengan kolom <code>ulasan</code>. Hasilnya dapat diunduh.</p></div>",
        unsafe_allow_html=True,
    )
    d2.markdown(
        '<div class="panel"><h4>Batasan penting</h4><p>Dataset latih dibuat dari pola kalimat simulasi sehingga akurasi tinggi '
        "tidak mencerminkan kinerja pada ulasan nyata. Hasil adalah alat bantu, bukan keputusan akhir.</p></div>",
        unsafe_allow_html=True,
    )

# ---- Tab 4: Model & performa --------------------------------------------------
with tab_model:
    st.markdown("##### :material/neurology: Ringkasan model")
    mm = st.columns(4)
    mm[0].metric("Akurasi uji", persen(metrik["akurasi"]))
    mm[1].metric("F1 macro", persen(metrik["f1_macro"]))
    mm[2].metric("Data latih / uji", f"{metrik['n_train']:,} / {metrik['n_test']:,}")
    mm[3].metric("Jumlah fitur kata", f"{metrik['n_fitur']:,}")

    a, b = st.columns([1.1, 2], gap="large")
    with a:
        st.markdown("##### :material/grid_on: Confusion matrix")
        cm = pd.DataFrame(metrik["confusion"], index=metrik["kelas"], columns=metrik["kelas"])
        cm.index.name = "Asli \\ Prediksi"
        st.dataframe(cm)
        st.caption("Baris = label asli, kolom = label prediksi.")
    with b:
        st.markdown("##### :material/key: Kata dengan bobot terbesar per kelas")
        teratas = kata_teratas(model, 6)
        cc = st.columns(3)
        for col, k in zip(cc, KELAS):
            col.markdown(f"**{k}**")
            col.bar_chart(teratas[k].sort_values(), horizontal=True, color=WARNA[k], height=230)

    st.markdown("##### :material/bolt: Performa & caching")
    st.write(
        f"Model dimuat pertama kali dalam **{waktu_muat_awal * 1000:.1f} ms** dan disimpan di memori melalui "
        "`@st.cache_resource`. Dataset, metrik, dan kata teratas memakai `@st.cache_data`, sehingga tidak dihitung ulang "
        "pada setiap interaksi widget."
    )
    if st.button("Jalankan benchmark pemuatan model", icon=":material/speed:"):
        with st.spinner("Mengukur waktu muat model..."):
            ulang = 5
            tanpa = [muat_model_tanpa_cache() for _ in range(ulang)]
            dengan = []
            for _ in range(ulang):
                t0 = time.perf_counter()
                muat_model()
                dengan.append(time.perf_counter() - t0)
        r_tanpa, r_dengan = np.mean(tanpa) * 1000, np.mean(dengan) * 1000
        x = st.columns(3)
        x[0].metric("Tanpa cache", f"{r_tanpa:.2f} ms")
        x[1].metric("Dengan cache", f"{r_dengan:.4f} ms")
        x[2].metric("Percepatan", f"{r_tanpa / max(r_dengan, 1e-6):,.0f}x")
        st.caption(f"Rata-rata dari {ulang} pengukuran. Nilai absolut bergantung pada spesifikasi server.")

st.markdown('<div class="foot">SuaraKelas &middot; Tugas Pertemuan 12 &middot; Gusti Clara Tsunami</div>', unsafe_allow_html=True)
