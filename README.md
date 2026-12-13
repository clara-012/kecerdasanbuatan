# SuaraKelas - Analisis Sentimen Ulasan Pembelajaran

Prototipe aplikasi web AI berbasis **Streamlit** (Tugas Pertemuan 12: Deployment, UI/UX, dan Optimasi Performa).
Model NLP (TF-IDF + Logistic Regression) mengklasifikasikan ulasan pembelajaran menjadi **Positif**, **Netral**, atau **Negatif**,
lengkap dengan tingkat keyakinan, sorotan kata yang berpengaruh, dan saran tindak lanjut bagi pendidik.

> Dataset bersifat **simulasi** (dirangkai dari pola kalimat dengan `generate_data.py`), bukan ulasan siswa sebenarnya.
> Akurasi yang tinggi mencerminkan pola data yang sederhana, bukan kinerja pada data nyata.

## Fitur
- Layout: `st.sidebar` (pengaturan), `st.tabs` (Analisis, Analisis Massal, Panduan, Model & Performa), `st.columns` (alur kerja dua kolom)
- Input: `text_area`, `slider`, `selectbox`, `radio`, `file_uploader` (CSV)
- Hasil: label + probabilitas tiap kelas, `st.success/warning/info`, sorotan kata, grafik kata kunci, arti hasil
- Error handling: ulasan kosong/terlalu pendek/tidak dikenali, kolom CSV hilang, format/encoding salah, ukuran file, file model hilang
- Optimasi: `@st.cache_resource` (model), `@st.cache_data` (dataset, metrik, kata teratas, template), `st.spinner` + `st.progress`, benchmark cache di tab Model
- `st.session_state` untuk riwayat analisis dan isi kotak ulasan

## Struktur
```
app.py, generate_data.py, train_model.py, requirements.txt
data/dataset_ulasan.csv, data/contoh_ulasan_massal.csv
model/model_sentimen.joblib, model/metrik.json
assets/logo.svg, assets/favicon.png
.streamlit/config.toml
```

## Menjalankan lokal
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
(Opsional) latih ulang: `python generate_data.py && python train_model.py`

## Deploy ke Streamlit Community Cloud
1. Push seluruh isi folder ke repositori GitHub (folder `model/` dan `data/` wajib ikut).
2. Buka https://share.streamlit.io, login dengan GitHub, klik **Create app**.
3. Pilih repositori, branch `main`, main file `app.py`; pilih Python 3.11 atau 3.12; klik **Deploy**.
