# ⚡ DeepCrypto Forecast: Fintech Bitcoin Analytics Board

![Streamlit](https://img.shields.io/badge/Streamlit-1.57.0-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21.0-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)

Repositori ini berisi implementasi web dashboard interaktif untuk memprediksi harga penutupan Bitcoin menggunakan perbandingan model statistik klasik dan *deep learning*. Proyek ini dikembangkan sebagai bagian dari penelitian skripsi dengan judul **"Analisis Komparatif Model Statistik (ARIMA) dan Deep Learning (LSTM, GRU) dalam Forecasting Harga Bitcoin Berbasis Web Dashboard"**.

Dashboard ini dirancang dengan antarmuka bergaya *fintech* profesional yang memungkinkan pengguna memantau visualisasi perbandingan prediksi secara interaktif.

## 🚀 Fitur Utama

- **Komparasi 3 Model AI/Statistik:** Membandingkan secara langsung hasil *forecasting* 1-langkah ke depan dari model **ARIMA**, **LSTM**, dan **GRU**.
- **Interactive Fintech Chart:** Visualisasi rentang harga (*High-Low*) dan garis pergerakan harga historis yang digabungkan dengan marker prediksi menggunakan pustaka Plotly.
- **Sequential Time Window:** Menggunakan 29 hari data historis dan 1 hari data input (*Open, High, Low*) untuk membentuk tensor fitur prediksi.
- **Real-time Metrics:** Menampilkan persentase perubahan (*delta*) prediksi harga *Close* terhadap harga *Open* masukan.

## 📊 Dataset

Dataset riwayat pergerakan harga Bitcoin yang digunakan dalam penelitian ini diperoleh langsung dari platform agregator aset kripto **CoinMarketCap**. Data dimuat menggunakan format lembar kerja Excel. Data historis yang digunakan memiliki rentang dimensi awal dari **01 Januari 2020** hingga **08 Mei 2026** (2320 baris). Fitur kuantitatif yang diproses meliputi `Buka` (Open), `Tinggi` (High), `Rendah` (Low), `Tutup` (Close), `Volume`, dan `Kapitalisasi pasar`.

## 🛠️ Struktur Direktori

Berdasarkan struktur kode, proyek ini memerlukan pengaturan direktori sebagai berikut:

```text
.
├── app.py                           # Skrip utama web dashboard Streamlit
├── dataset_btc_CoinMarketCap.xlsx   # Dataset historis untuk sequential window
├── requirements.txt                 # Daftar dependensi pustaka Python
└── saved_models/                    # Direktori penyimpanan artefak model
    ├── scaler_X.pkl                 # Scaler fitur input
    ├── scaler_y.pkl                 # Scaler fitur target
    ├── model_arima.pkl              # Hasil training model ARIMA
    ├── model_lstm.keras             # Hasil training model LSTM
    └── model_gru.keras              # Hasil training model GRU
```

## 💻 Instalasi dan Penggunaan

1. **Kloning Repositori:**
   ```bash
   git clone https://github.com/username/deepcrypto-forecast.git
   cd deepcrypto-forecast
   ```

2. **Buat Virtual Environment (Opsional namun direkomendasikan):**
   ```bash
   python -m venv env
   source env/bin/activate  # Untuk Windows: env\Scripts ctivate
   ```

3. **Instalasi Dependensi:**
   Pastikan Anda menginstal seluruh dependensi yang terdapat pada `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

4. **Jalankan Aplikasi Streamlit:**
   ```bash
   streamlit run app.py
   ```

5. **Akses Dashboard:**
   Aplikasi akan terbuka otomatis di peramban web pada alamat lokal default (biasanya `http://localhost:8501`).

## ⚙️ Parameter Input Sesi

Pengguna dapat melakukan sesi input harga melalui *sidebar* pada dashboard dengan memasukkan parameter harian yang berjalan:
- **Harga Pembukaan / Open (Rp)**
- **Harga Tertinggi / High (Rp)**
- **Harga Terendah / Low (Rp)**

Sistem secara otomatis akan memvalidasi rentang harga (misal: *High* harus lebih tinggi dari *Low* dan *Open*) sebelum mengeksekusi *pipeline* prediksi dari ketiga model AI Engine.

## 🧑‍💻 Tentang Pengembang

Dikembangkan oleh **Ridwana Septian Nurardian**, mahasiswa Program Studi Informatika di Universitas Bina Sarana Informatika. Penelitian ini diinisiasi untuk merancang solusi interaktif di bidang Data Science dan AI Engineering, khususnya dalam pemodelan *time series* pasar kripto.
