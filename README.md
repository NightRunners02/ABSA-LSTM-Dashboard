# 🛡️ PeduliLindungi ABSA-LSTM Dashboard

> **Dashboard Analisis Sentimen Berbasis Aspek (Aspect-Based Sentiment Analysis) pada Ulasan Aplikasi PeduliLindungi Menggunakan Metode Long Short-Term Memory (LSTM) Berbasis TensorFlow.js & Web Worker Multi-Threaded.**

---

<p align="center">
  <img src="https://img.shields.io/badge/React-19.0.1-61DAFB?style=for-the-badge&logo=react&logoColor=black" alt="React 19" />
  <img src="https://img.shields.io/badge/TypeScript-5.x-3178C6?style=for-the-badge&logo=typescript&logoColor=white" alt="TypeScript" />
  <img src="https://img.shields.io/badge/TensorFlow.js-4.22.0-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow.js" />
  <img src="https://img.shields.io/badge/Tailwind_CSS-4.3.3-38B2AC?style=for-the-badge&logo=tailwind-css&logoColor=white" alt="Tailwind CSS" />
  <img src="https://img.shields.io/badge/Vite-8.3.0-646CFF?style=for-the-badge&logo=vite&logoColor=white" alt="Vite" />
  <img src="https://img.shields.io/badge/Web_Workers-Multi--threaded-4B5563?style=for-the-badge&logo=webassembly&logoColor=white" alt="Web Workers" />
  <img src="https://img.shields.io/badge/Recharts-3.11.1-22C55E?style=for-the-badge" alt="Recharts" />
  <img src="https://img.shields.io/badge/Data_Capacity-200k%2B_Rows-blue?style=for-the-badge" alt="Data Capacity" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License" />
</p>

---

## 📑 Daftar Isi

- [Tentang Proyek](#-tentang-proyek)
- [Fitur Utama](#-fitur-utama)
- [Arsitektur Sistem & Multi-Threading](#-arsitektur-sistem--multi-threading)
- [Arsitektur Model ABSA-LSTM](#-arsitektur-model-absa-lstm)
- [Struktur Modul Aplikasi](#-struktur-modul-aplikasi)
- [Spesifikasi Dataset](#-spesifikasi-dataset)
- [Optimasi Performa 197k+ Data](#-optimasi-performa-197k-data)
- [Panduan Instalasi & Menjalankan](#-panduan-instalasi--menjalankan)
- [Struktur Direktori](#-struktur-direktori)
- [Lisensi](#-lisensi)

---

## 🎯 Tentang Proyek

Aplikasi ini merupakan implementasi sistem komprehensif untuk penelitian skripsi/riset komputasi analitik dengan judul:
> **"Rancang Bangun Dashboard dan Analisis Sentimen Berbasis Aspek pada Ulasan Aplikasi Peduli Lindungi Menggunakan Metode Long Short-Term Memory (LSTM)"**

Seluruh proses komputasi—mulai dari parsing file CSV berukuran besar (197.000+ baris data `DF_PeduliLindungi_ABSA.csv`), pra-pemrosesan teks bahasa Indonesia, pelatihan model *Deep Learning* (LSTM) melalui TensorFlow.js dengan akselerasi WebGL, hingga evaluasi matriks klasifikasi (Confusion Matrix, Classification Report, dan Macro F1-Score)—dijalankan **100% pada peramban web (client-side)** tanpa server backend analitik yang berat.

---

## ✨ Fitur Utama

- **⚡ Pemrosesan Dataset Berkecepatan Tinggi (Zero UI Blocking)**:
  Mampu mem-parsing, memvalidasi, dan mengindeks lebih dari **197.000+ ulasan** dalam hitungan detik menggunakan *streaming chunks* PapaParse dan Web Workers terdedikasi.
- **🧠 Arsitektur Model ABSA-LSTM Mutakhir**:
  Mengintegrasikan representasi sekuensial ulasan dengan informasi aspek melalui teknik *Dual-Embedding Fusion* atau *Aspect-Prefix Token Conditioning*.
- **📊 Pelatihan Model Real-Time di Browser**:
  Menyediakan monitor visual metrik per *epoch* dan *batch* (Loss & Accuracy), didukung mekanisme *Early Stopping* dan *Restore Best Weights*.
- **🔬 Evaluasi Komprehensif Berstandar Bab IV Skripsi**:
  Menghasilkan *Confusion Matrix*, *Classification Report* (Accuracy, Precision, Recall, Macro F1, Weighted F1), serta evaluasi metrik terperinci per kategori aspek.
- **📈 Visualisasi Interaktif & Estetik**:
  Didukung oleh Recharts dengan tema ganda (*Dark Mode* / *Light Mode*), pemisahan proporsi aspek, dan sebaran kelas sentimen (Positif, Netral, Negatif).
- **💾 Ekspor Data Prediksi**:
  Mengekspor seluruh hasil klasifikasi data uji ke dalam format CSV yang dilengkapi confidence score dan status validasi.

---

## 🏗️ Arsitektur Sistem & Multi-Threading

Untuk menjamin antarmuka pengguna (UI) tetap responsif pada 60 FPS saat memproses dataset ratusan ribu baris dan melatih model jaringan saraf, sistem menerapkan arsitektur *Decoupled Multi-Threaded Workers*:

```
┌─────────────────────────────────────────────────────────────┐
│                    Main UI Thread (React 19)                │
│  - Reactive Dashboard, KPI Cards & Visual Recharts          │
│  - Instant Navigation & Zero-Suspense View Transitions      │
└──────────────┬───────────────────────────────┬──────────────┘
               │                               │
       postMessage / Transferable      postMessage / Transferable
               │                               │
               ▼                               ▼
┌──────────────────────────────┐ ┌────────────────────────────┐
│   Data Worker (Background)   │ │  Train Worker (Background) │
│  - PapaParse Stream 16MB     │ │  - TensorFlow.js Engine    │
│  - Fast FNV-1a Hashing       │ │  - WebGL GPU Acceleration  │
│  - Slang Normalization       │ │  - Dual Embedding LSTM Fit │
│  - O(1) TypedArray Indexing  │ │  - Batched Inference Eval │
└──────────────────────────────┘ └────────────────────────────┘
```

---

## 🧬 Arsitektur Model ABSA-LSTM

Model ABSA dirancang untuk memahami hubungan semantik antara konteks teks ulasan dengan aspek spesifik aplikasi PeduliLindungi yang sedang dievaluasi:

```
[ Input Sekuens Teks ]      [ Input ID Aspek ]
         │                           │
  Embedding Layer             Embedding Layer
  (Dimensi: 32)               (Dimensi: 16)
         │                           │
    LSTM Layer                       │
    (Units: 32)                      │
         │                           │
         └─────────────┬─────────────┘
                       ▼
            Concatenate (Fusion Layer)
                       ▼
             Dropout Layer (p = 0.25)
                       ▼
           Dense Layer (Projection)
                       ▼
             Dropout Layer (p = 0.125)
                       ▼
       Dense Softmax (Output Sentimen)
```

---

## 📦 Struktur Modul Aplikasi

Aplikasi terbagi menjadi **7 modul terintegrasi** yang mencerminkan metodologi penelitian ilmiah:

| No | Modul | Deskripsi Fungsional |
|:--:|:---|:---|
| **01** | **Dashboard Utama** | Menampilkan ringkasan eksekutif KPI (Total Ulasan, Sentimen Positif/Negatif, Total Aspek, Akurasi Model), grafik Pie sentimen, Stacked Bar Chart 10 aspek teratas, dan pratinjau ulasan terkini. |
| **02** | **Dataset Management** | Mengunggah file CSV, deteksi otomatis delimiter (koma/titik koma/tab), pemetaan kolom otomatis, pembersihan baris duplikat/kosong, filter label sentimen, serta pratinjau dataset instan. |
| **03** | **Text Preprocessing** | Mengonfigurasi tahapan pipeline NLP: *Case Folding*, *Text Cleaning*, *Normalisasi Slang Bahasa Indonesia*, *Stopword Removal* (mempertahankan kata negasi), *Stemming*, dan inspeksi tahapan token. |
| **04** | **Pemodelan & Training** | Konfigurasi hyperparameter LSTM (*learning rate*, *batch size*, *embedding dim*, *LSTM units*, *epochs*, *train-test split*, dll.), monitor grafik *Loss* & *Accuracy* *real-time*, dan *Early Stopping*. |
| **05** | **Evaluasi Model** | Metrik performa lengkap: *Confusion Matrix* interaktif, tabel *Classification Report* per kelas (Precision, Recall, F1), riwayat grafik pelatihan, serta detail konfigurasi model terlatih. |
| **06** | **Analisis Aspek** | Analisis mendalam per aspek: *Stacked Bar Chart* sentimen tiap aspek, perbandingan metrik evaluasi (Accuracy/Precision/Recall/F1) per aspek, dan distribusi proporsi ulasan per kategori. |
| **07** | **Hasil Klasifikasi** | Tabel penelusuran hasil inferensi data uji secara paginated, filter ulasan benar/salah (*Correct / Incorrect*), pencarian teks instan, dan fitur unduh hasil klasifikasi ke CSV. |

---

## 📊 Spesifikasi Dataset

Aplikasi dioptimalkan untuk memproses dataset **`DF_PeduliLindungi_ABSA.csv`** dengan skema kolom berikut:

| Nama Kolom | Tipe Data | Deskripsi |
|:---|:---|:---|
| `comment` | String | Teks asli ulasan pengguna dari Google Play Store / App Store |
| `preprocess` | String | Teks ulasan yang telah melalui tahapan pra-pemrosesan awal |
| `sentiment` | String | Label sentimen ulasan (`Positive`, `Negative`, `Neutral`) |
| `aspect` | String | Kategori aspek yang dinilai (contoh: *Fitur*, *Aksesibilitas*, *Performa*, *Sertifikat*, dll.) |

---

## ⚡ Optimasi Performa (197k+ Data)

1. **Direct Preview Streaming**: Baris pratinjau pertama (15 baris) dikirim langsung bersamaan dengan respon parsing CSV sehingga tabel muncul seketika (0 ms delay).
2. **Fast Dual-Hash Duplication Detection**: Algoritma hashing 53-bit tanpa alokasi closure objek di memori, mereduksi waktu deteksi duplikat dari puluhan detik menjadi <40 ms pada 197.000 data.
3. **Preprocessed Column Fast-Path**: Lewati komputasi regex berat secara redundan saat kolom `preprocess` telah tersedia di dataset.
4. **TypedArray PredStore**: Hasil prediksi pengujian (~40.000+ data uji) disimpan menggunakan buffer `Int32Array`, `Uint8Array`, dan `Float32Array` untuk meminimalkan beban *Garbage Collector* (GC).
5. **Debounced Responsive Charts**: Penyesuaian render SVG Recharts secara terukur untuk mencegah *layout thrashing* pada browser.

---

## 🚀 Panduan Instalasi & Menjalankan

### Prasyarat
- [Node.js](https://nodejs.org/) (versi 18.x atau lebih baru)
- npm (versi 9.x atau lebih baru)

### Langkah-Langkah

1. **Clone repositori**:
   ```bash
   git clone https://github.com/username/absa-lstm-pedulilindungi.git
   cd absa-lstm-pedulilindungi
   ```

2. **Pasang dependensi**:
   ```bash
   npm install
   ```

3. **Jalankan server pengembangan (Development Server)**:
   ```bash
   npm run dev
   ```
   Aplikasi akan terbuka pada `http://localhost:3000`.

4. **Validasi sintaks dan tipe data (Linting)**:
   ```bash
   npm run lint
   ```

5. **Build untuk produksi (Production Build)**:
   ```bash
   npm run build
   ```

---

## 📁 Struktur Direktori

```text
├── src/
│   ├── components/             # Komponen antarmuka pengguna (Views & Cards)
│   │   ├── AspectAnalysisView.tsx   # Tampilan analisis per aspek
│   │   ├── DatasetView.tsx          # Manajemen dataset & pratinjau
│   │   ├── EmptyStatePanel.tsx      # Komponen state kosong
│   │   ├── ErrorBoundary.tsx        # Penanganan error global
│   │   ├── EvaluationView.tsx       # Evaluasi metrik & confusion matrix
│   │   ├── ModelingView.tsx         # Pelatihan LSTM & monitor grafis
│   │   ├── OverviewDashboard.tsx    # Dashboard utama (KPI & sebaran)
│   │   ├── PreprocessingView.tsx    # Konfigurasi pipeline NLP
│   │   └── ResultsTableView.tsx     # Tabel data hasil klasifikasi
│   ├── context/
│   │   └── ThemeContext.tsx         # Context tema (Dark/Light mode & chart theme)
│   ├── types/
│   │   └── absa.ts                  # Deklarasi tipe TypeScript untuk seluruh aplikasi
│   ├── utils/
│   │   ├── absaModel.ts             # Definisi model & kompilasi TensorFlow.js
│   │   ├── csvParser.ts             # Parser CSV & deteksi delimiter otomatis
│   │   ├── formatters.ts            # Formatter angka, persentase, byte, & warna sentimen
│   │   ├── metrics.ts               # Penghitungan Confusion Matrix & F1-Score
│   │   ├── preprocessing.ts         # Kamus slang, stopword & pipeline NLP Indonesia
│   │   ├── trainWorkerClient.ts     # Client antarmuka untuk worker training
│   │   └── workerClient.ts          # Client antarmuka untuk worker data
│   ├── workers/
│   │   ├── dataWorker.ts            # Web Worker untuk parsing CSV, hashing & tokenisasi
│   │   └── trainWorker.ts           # Web Worker untuk eksekusi training TensorFlow.js
│   ├── App.tsx                      # Entry point antarmuka & state koordinator utama
│   ├── index.css                    # Definisi styling Tailwind CSS
│   └── main.tsx                     # Entry point React DOM
├── package.json
├── tsconfig.json
└── vite.config.ts
```

---

## 📄 Lisensi

Proyek ini didistribusikan di bawah lisensi [MIT](LICENSE). Bebas digunakan untuk keperluan riset akademis, pengembangan ilmu pengetahuan, dan studi komputasi analisis sentimen.
