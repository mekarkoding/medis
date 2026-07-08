# Alur Kerja Sistem AI Medis — Penjelasan untuk Tim Medika

Dokumen ini menjelaskan **bagaimana sistem bekerja dari awal sampai akhir**, tanpa perlu paham pemrograman.

---

## 1. Apa tujuan sistem ini?

Sistem ini membantu **tim kesehatan di desa** menilai **risiko** pasien terhadap 3 kondisi:

| Model | Kondisi yang dinilai |
|-------|----------------------|
| **Jantung (Cardio)** | Risiko penyakit kardiovaskular |
| **Stroke** | Risiko stroke |
| **Diabetes** | Risiko diabetes |

> **Penting:** Ini adalah alat **skrining / pendukung keputusan**, bukan diagnosis definitif. Keputusan klinis tetap pada tenaga medis.

---

## 2. Data yang diinput tim lapangan (7 nilai)

Tim hanya mengisi **7 pengukuran** ini:

| Input API | Nama umum | Satuan | Keterangan |
|-----------|-----------|--------|------------|
| `sistolik` | Tekanan darah sistolik | mmHg | Angka atas |
| `diastolik` | Tekanan darah diastolik | mmHg | Angka bawah |
| `gula_darah` | Gula darah | mg/dL | Diasumsikan **puasa** |
| `kolesterol` | Kolesterol total | mg/dL | |
| `asam_urat` | Asam urat | mg/dL | **Tidak dipakai** model (belum ada di dataset) |
| `tinggi_badan` | Tinggi badan | cm | |
| `berat_badan` | Berat badan | kg | |

Dari tinggi & berat, sistem otomatis menghitung **IMT (BMI)**.

---

## 3. Gambaran besar alur sistem

```mermaid
flowchart LR
    A[Tim lapangan<br/>input 7 nilai] --> B[Sistem ubah ke<br/>format model]
    B --> C1[Model Jantung]
    B --> C2[Model Stroke]
    B --> C3[Model Diabetes]
    C1 --> D1[Probabilitas risiko jantung]
    C2 --> D2[Probabilitas risiko stroke]
    C3 --> D3[Probabilitas risiko diabetes]
    D1 --> E[Hasil: rendah / tinggi<br/>+ angka probabilitas]
    D2 --> E
    D3 --> E
```

**Dua fase utama:**

1. **Pelatihan (training)** — dilakukan sekali (atau saat data baru tersedia), membuat 3 model dari dataset historis.
2. **Prediksi (inference)** — setiap kali pasien diperiksa, tim input 7 nilai → sistem langsung beri skor risiko.

---

## 4. Dari 7 input → fitur tiap model

Setiap model **tidak memakai semua 7 nilai langsung**. Sistem mengubah input menjadi variabel yang relevan secara klinis:

### Model Jantung (6 variabel)

| Variabel model | Sumber dari input |
|----------------|-------------------|
| Tekanan sistolik | `sistolik` |
| Tekanan diastolik | `diastolik` |
| Tinggi badan | `tinggi_badan` |
| Berat badan | `berat_badan` |
| Kolesterol (kategori 1–3) | `kolesterol` → normal / sedang / tinggi |
| Gula darah (kategori 1–3) | `gula_darah` → normal / prediabetes / diabetes |

**Aturan kolesterol (mg/dL):**
- Kategori 1: &lt; 200 (normal)
- Kategori 2: 200–239 (sedang)
- Kategori 3: ≥ 240 (tinggi)

**Aturan gula darah puasa (mg/dL):**
- Kategori 1: &lt; 100 (normal)
- Kategori 2: 100–125 (prediabetes)
- Kategori 3: ≥ 126 (diabetes)

---

### Model Stroke (3 variabel)

| Variabel model | Sumber dari input |
|----------------|-------------------|
| Gula darah rata-rata | `gula_darah` |
| IMT (BMI) | dihitung dari `tinggi_badan` + `berat_badan` |
| Hipertensi (ya/tidak) | `sistolik` ≥ 140 **atau** `diastolik` ≥ 90 → ya (1) |

---

### Model Diabetes (3 variabel)

| Variabel model | Sumber dari input |
|----------------|-------------------|
| Tekanan darah tinggi (ya/tidak) | `sistolik` ≥ 140 **atau** `diastolik` ≥ 90 → ya (1) |
| Kolesterol tinggi (ya/tidak) | `kolesterol` ≥ 200 → ya (1) |
| IMT (BMI) | dihitung dari `tinggi_badan` + `berat_badan` |

---

## 5. Alur pelatihan model (training pipeline)

Ini yang terjadi saat menjalankan `python app.py train` atau notebook evaluasi:

```mermaid
flowchart TD
    subgraph Data
        D1[Dataset Jantung<br/>~70.000 pasien]
        D2[Dataset Stroke<br/>~5.000 pasien]
        D3[Dataset Diabetes<br/>~70.000 pasien]
    end

    subgraph Tiap model
        S1[Bagi data: 80% latih, 20% uji]
        S2[Latih XGBoost<br/>algoritma pohon keputusan]
        S3[Kalibrasi probabilitas<br/>agar skor lebih realistis]
        S4[Atur ambang batas<br/>threshold optimal]
        S5[Simpan model ke folder models/]
    end

    D1 --> S1
    D2 --> S1
    D3 --> S1
    S1 --> S2 --> S3 --> S4 --> S5
```

### Teknik khusus per model

| Model | Teknik tambahan | Alasan |
|-------|-----------------|--------|
| Jantung | Kalibrasi + penyesuaian threshold | Menyeimbangkan sensitivitas & spesifisitas |
| Stroke | **SMOTE** + bobot kelas + threshold recall | Kasus stroke jarang (~5%), perlu lebih banyak "tangkap" risiko |
| Diabetes | Kalibrasi + penyesuaian threshold | Data relatif seimbang |

**SMOTE (untuk stroke):** menambah contoh sintetis pasien stroke saat latih, agar model tidak selalu memprediksi "tidak stroke".

**Threshold (ambang batas):** bukan selalu 50%. Sistem memilih angka terbaik per model:
- Jantung & diabetes: optimalkan **F1** (keseimbangan)
- Stroke: optimalkan **recall** (lebih sensitif — lebih banyak yang di-flag risiko)

---

## 6. Alur prediksi saat pemeriksaan pasien

```mermaid
sequenceDiagram
    participant Tim as Tim kesehatan desa
    participant API as Aplikasi / API
    participant M as Model tersimpan

    Tim->>API: Kirim 7 nilai pasien
    API->>API: Hitung BMI, hipertensi, kategori kolesterol/gula
    API->>M: Kirim fitur ke 3 model
    M-->>API: Probabilitas risiko (0.0 – 1.0)
    API->>API: Bandingkan dengan threshold model
    API-->>Tim: Hasil: rendah/tinggi + probabilitas
```

### Contoh input

```json
{
  "sistolik": 140,
  "diastolik": 90,
  "gula_darah": 110,
  "kolesterol": 220,
  "asam_urat": 6.5,
  "tinggi_badan": 165,
  "berat_badan": 70
}
```

### Contoh output (satu model)

```json
{
  "disease": "diabetes",
  "prediction": 1,
  "probability": 0.62,
  "threshold": 0.39,
  "risk_label": "high"
}
```

| Field | Arti untuk tim medika |
|-------|----------------------|
| `probability` | Perkiraan risiko 0–100% (0.62 = 62%) |
| `prediction` | 0 = risiko rendah, 1 = risiko tinggi |
| `risk_label` | `"low"` atau `"high"` — mudah dibaca |
| `threshold` | Batas yang dipakai model untuk memutuskan tinggi/rendah |

---

## 7. Cara membaca performa model (hasil evaluasi)

Angka dari evaluasi terakhir (data uji 20%):

| Model | Akurasi | Sensitivitas (Recall) | Spesifisitas* | ROC-AUC |
|-------|---------|------------------------|---------------|---------|
| **Jantung** | 71% | 75% | ~66% | 0.78 |
| **Stroke** | 73% | 36% | ~74% | 0.57 |
| **Diabetes** | 70% | 84% | ~56% | 0.77 |

\*Spesifisitas diperkirakan dari confusion matrix.

### Arti istilah (bahasa medis)

| Istilah ML | Arti klinis |
|------------|-------------|
| **Sensitivitas (Recall)** | Berapa banyak pasien **benar-benar berisiko** yang berhasil terdeteksi |
| **Spesifisitas** | Berapa banyak pasien **sehat** yang benar dikatakan rendah risiko |
| **Presisi** | Dari yang di-flag tinggi risiko, berapa persen yang memang berisiko |
| **ROC-AUC** | Kemampuan membedakan risiko tinggi vs rendah (1.0 sempurna, 0.5 seperti tebakan) |

### Interpretasi praktis

- **Jantung & diabetes:** performa cukup baik untuk skrining awal dengan input terbatas.
- **Stroke:** masih **lemah** — sensitivitas 36% artinya banyak kasus risiko bisa terlewat. Model stroke hanya pakai 3 variabel; dataset asli juga tidak punya tekanan darah mentah. **Jangan andalkan sendiri untuk keputusan stroke.**

---

## 8. Keterbatasan yang perlu diketahui tim medika

1. **Bukan pengganti dokter** — hasil hanya rekomendasi skrining.
2. **Asam urat diabaikan** — belum ada di data latih.
3. **Gula darah diasumsikan puasa** — jika random glucose, kategori bisa salah.
4. **Dataset campuran sumber** — data latih dari survei internasional, bukan populasi desa Anda. Akurasi di lapangan bisa berbeda.
5. **Stroke paling tidak akurat** — butuh variabel tambahan (usia, merokok, riwayat) untuk model yang lebih baik.
6. **Threshold stroke rendah (0.05)** — sengaja sensitif: lebih banyak pasien di-flag risiko, tapi banyak juga **false positive**.

---

## 9. File & cara menjalankan

| File | Fungsi |
|------|--------|
| `app.py` | Latih model + jalankan API |
| `model_evaluation.ipynb` | Notebook grafik & metrik (bisa di-run sendiri) |
| `models/*.joblib` | Model yang sudah dilatih |
| `models/training_metrics.json` | Angka evaluasi lengkap |

```bash
# Latih ulang model
python app.py train

# Jalankan API
python app.py serve
# Buka http://127.0.0.1:8000/docs untuk uji input
```

---

## 10. Ringkasan satu kalimat

> Tim input **7 tanda vital** → sistem hitung BMI & flag hipertensi/kolesterol → **3 model AI** masing-masing memberi **probabilitas risiko** jantung, stroke, dan diabetes → hasil **rendah/tinggi** membantu tim medika memprioritaskan rujukan, **bukan menggantikan pemeriksaan klinis lengkap**.

---

*Dibuat untuk program KKN kesehatan desa — versi pipeline saat ini menggunakan XGBoost dengan kalibrasi probabilitas dan penyesuaian threshold.*
