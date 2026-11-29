# Hourly Bike Demand Forecasting with SimpleRNN, LSTM, and GRU

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<username>/bike-demand-rnn-lstm-gru/blob/main/notebooks/bike_demand_rnn_lstm_gru.ipynb)

Tugas *RNN and LSTM Practice*: menerapkan RNN/LSTM pada kasus nyata, yaitu memprediksi jumlah penyewaan sepeda per jam.

**Penulis:** [Nama Anda] · **Mata kuliah:** [Nama mata kuliah] · **Tahun:** 2026

## Daftar Isi
1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)

## 1. Introduction
Recurrent Neural Network (RNN) dirancang untuk data berurutan karena menyimpan informasi dari langkah waktu sebelumnya.
SimpleRNN sulit mempelajari ketergantungan jangka panjang karena *vanishing gradient*. LSTM dan GRU mengatasinya dengan
mekanisme gerbang (*gate*) yang mengatur informasi apa yang disimpan atau dilupakan.

Proyek ini menerapkan ketiga model tersebut pada data deret waktu nyata dan membandingkannya dengan dua baseline sederhana.

## 2. Case Description
**Masalah:** pengelola sistem sepeda sewa perlu mengetahui berapa sepeda yang akan disewa pada jam berikutnya.
Permintaan yang diremehkan membuat stasiun kehabisan sepeda, sedangkan permintaan yang dilebihkan membuat sepeda menganggur
dan menaikkan biaya operasional.

**Tujuan:** memprediksi jumlah penyewaan sepeda pada jam berikutnya (`cnt`) dari 24 sampai 48 jam sebelumnya.

**Pendekatan:** regresi deret waktu dengan metrik MAE dan RMSE pada data uji, dibandingkan dengan dua baseline:
1. *sama dengan jam lalu*: prediksi = jumlah penyewaan satu jam sebelumnya.
2. *sama dengan kemarin*: prediksi = jumlah penyewaan 24 jam sebelumnya.

## 3. Data Description
- **Sumber:** [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), file `hour.csv`.
- **Isi:** catatan penyewaan sepeda per jam dari sistem Capital Bikeshare, Washington D.C., tahun 2011 sampai 2012.
- **Ukuran:** 17.379 baris, 17 kolom.
- **Target:** `cnt` (jumlah penyewaan per jam).
- **Fitur yang dipakai:** suhu (`temp`, `atemp`), kelembapan (`hum`), kecepatan angin (`windspeed`), kondisi cuaca (`weathersit`),
  hari libur (`holiday`), hari kerja (`workingday`), serta jam dan hari dalam seminggu.

**Preprocessing**
- Jam dan hari diubah ke bentuk sin/cos karena bersifat siklik (jam 23 dekat dengan jam 0).
- Data dibagi menurut urutan waktu, tanpa diacak: 70% latih, 15% validasi, 15% uji.
- Normalisasi MinMax dipelajari hanya dari data latih untuk mencegah kebocoran data.
- Data diubah menjadi jendela geser (*sliding window*) 24 atau 48 jam sebagai input, dengan `cnt` jam berikutnya sebagai target.

**Keterbatasan:** sebagian kecil jam tidak ada di dataset asli (±17.379 baris dari ±17.544 jam) dan diabaikan, sehingga beberapa jendela
tidak benar-benar berurutan per jam.

## 4. Performance Analysis
### 4.1 Eksperimen 1: SimpleRNN vs LSTM (satu kali training, jendela 24 jam)
| Model | MAE | RMSE |
|---|---|---|
| Baseline: sama dengan jam lalu | 81,33 | 125,65 |
| Baseline: sama dengan kemarin | 80,53 | 133,41 |
| SimpleRNN | 34,60 | 53,83 |
| LSTM | 31,87 | 48,76 |

### 4.2 Eksperimen 2: variasi konfigurasi (rata-rata 3 seed, ± simpangan baku)
| Konfigurasi | MAE | RMSE |
|---|---|---|
| **GRU, jendela 48 + fitur jam target** | **28,86 ± 0,39** | **44,44 ± 0,56** |
| LSTM, jendela 48 + fitur jam target | 33,06 ± 1,40 | 51,75 ± 1,73 |
| LSTM, jendela 24 | 33,83 ± 1,39 | 53,39 ± 2,23 |
| LSTM, jendela 24 + fitur jam target | 33,94 ± 2,24 | 52,52 ± 2,98 |
| SimpleRNN, jendela 24 | 36,45 ± 1,30 | 55,91 ± 1,56 |
| LSTM 2 lapis, jendela 48 + fitur jam target | 37,54 ± 1,98 | 59,28 ± 2,78 |

Hasil di atas berasal dari menjalankan notebook di Google Colab.

### 4.3 Analisis
- **Model rekuren jauh lebih baik dari baseline.** Dengan MAE 28,86, GRU menurunkan error sekitar 64% dibanding baseline terbaik (MAE ±80,5).
  Rata-rata penyewaan sekitar 190 sepeda per jam, jadi galat rata-rata GRU sekitar 15% dari rata-rata itu.
- **LSTM sedikit lebih baik dari SimpleRNN** (MAE 33,83 vs 36,45 dengan jendela yang sama), sesuai teori bahwa gerbang membantu menangkap pola yang lebih panjang.
- **GRU terbaik dan paling stabil** antar seed (std MAE 0,39). Selisihnya dengan LSTM jendela 48 (±4 poin MAE) jauh di atas simpangan baku LSTM (±1,4), sehingga
  perbedaan ini tidak tampak sebagai kebetulan. Penjelasan yang masuk akal, yang belum diuji, adalah bahwa GRU punya parameter lebih sedikit sehingga lebih mudah dilatih pada data seukuran ini.
- **Fitur jam target dan jendela 48 jam tidak memberi keuntungan jelas pada LSTM.** Ketiga konfigurasi LSTM satu lapis (MAE 33 sampai 34) saling berdekatan dan selisihnya masih dalam rentang noise antar seed.
- **LSTM 2 lapis paling buruk** (MAE 37,54), bahkan di bawah SimpleRNN. Dugaan: model lebih dalam lebih sulit dilatih atau mengalami overfitting pada data ini. Ini belum diuji.
- **Hasil satu kali training bisa menyesatkan.** LSTM pada Eksperimen 1 mencapai MAE 31,87, sedangkan rata-rata 3 seed pada konfigurasi serupa adalah 33,83.
- **Asumsi:** fitur jam target memakai cuaca jam yang diprediksi, sehingga pada penggunaan nyata dibutuhkan prakiraan cuaca.

## 5. Coding
### Struktur repo
```
bike-demand-rnn-lstm-gru/
├── notebooks/
│   └── bike_demand_rnn_lstm_gru.ipynb   # seluruh kode: data, model, evaluasi, grafik
├── data/
│   └── README.md                        # cara mendapatkan hour.csv
├── requirements.txt
├── .gitignore
└── README.md
```

### Menjalankan di Google Colab
Klik badge **Open In Colab** di atas, lalu **Runtime → Run all**. Notebook mengunduh dataset otomatis dari UCI. Jika unduhan gagal,
unggah `hour.csv` ke `/content`. Disarankan memakai runtime GPU karena Eksperimen 2 melatih 18 model.

### Menjalankan secara lokal
```bash
git clone https://github.com/<username>/bike-demand-rnn-lstm-gru.git
cd bike-demand-rnn-lstm-gru
pip install -r requirements.txt
jupyter notebook notebooks/bike_demand_rnn_lstm_gru.ipynb
```

### Ringkasan model
Semua model memakai Adam, loss MSE, dan *early stopping* pada data validasi.
- **SimpleRNN / LSTM / GRU:** 1 lapis, 64 unit, dropout 0,2, Dense(32 atau 64, ReLU), Dense(1).
- **Fitur jam target:** vektor fitur jam yang diprediksi digabung (concatenate) dengan keluaran lapisan rekuren sebelum lapisan Dense.

## Referensi
- Fanaee-T, H., & Gama, J. (2014). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence*, 2, 113-127.
- UCI Machine Learning Repository: Bike Sharing Dataset. https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735-1780.
- Cho, K. et al. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *EMNLP*.
