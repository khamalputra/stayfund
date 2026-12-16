# PawLift Studio — Project Blueprint
**Hackathon:** [PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good/overview)  
**Target Awards:** Main Track · Budget Deployment (\$5,000) · Premium Feature (\$5,000)  
**Mode:** Solo (Python/ML + Web/UI)

---

## 1. Konsep Produk (Kombinasi RescueLift + FurFrame Studio)
**PawLift Studio** adalah sistem penggalangan dana digital *100% client-side* (biaya hosting & inference mendekati **\$0**) yang menggabungkan dua alur yang saling menguatkan:

1. **Shelter Mode (Data-Driven Urgency Router):**
   - Shelter memasukkan profil hewan (jenis, usia, ras, warna, kesehatan, deskripsi teks) + foto.
   - Model **Adoption Risk** (Tabular + NLP ringan) memprediksi:
     - *Skor Risiko Lama Teradopsi* (0–100)
     - *Estimasi Kategori Kecepatan Adopsi*
     - *Top 3 Rekomendasi Perbaikan Listing* (berdasarkan kontribusi fitur, mis. deskripsi terlalu singkat, kurang info vaksin/steril, pencahayaan foto).
   - Otomatis membuat widget **"Sponsor-a-Day"** yang memprioritaskan donasi ke hewan paling berisiko.

2. **Supporter / Pet Owner Mode (Shareable Donation Card Maker):**
   - Pemilik hewan atau donatur mengunggah foto hewan → *Client-side Image Analyzer* menghitung **Photo Appeal Score** & kualitas visual (kecerahan, kontras, ketajaman, framing).
   - Menghasilkan **Kartu Adopsi / Potret Hewan siap share** (Canvas API):
     - **Gratis:** Resolusi standar + watermark kecil *"Made with PawLift for PetFinder.my"*.
     - **Micro-Donation (\$2 simulasi/CTA):** Unlock HD tanpa watermark + **Sertifikat Digital "Sponsor 1 Hari Pakan"** untuk hewan berisiko tinggi.

---

## 2. Arsitektur Teknis (Biaya ~\$0 / 1.000 User)

```
┌─────────────────────────────────────────────────────────────┐
│                    KAGGLE NOTEBOOK (Offline)                │
│  1. EDA & Cleaning (PetFinder.my starter / Adoption + Photo)│
│  2. Model A: Adoption Risk (LightGBM + TF-IDF Ridge)        │
│  3. Model B: Photo Appeal (Light CV / MobileNetV3 → INT8)   │
│  4. Validation (CV, AUC/QWK/RMSE, Brier, Allocation Sim)    │
│  5. Export: model_risk.json / .onnx + feature_meta.json     │
└───────────────────────────┬─────────────────────────────────┘
                            │ (static files, < 5 MB total)
                            ▼
┌─────────────────────────────────────────────────────────────┐
│          WEB APP (Static Hosting: Vercel / CF Pages)        │
│  - Inference Tabular/NLP: Pure JS / ONNX Runtime Web        │
│  - Inference Foto: Canvas API + INT8 ONNX (di browser)      │
│  - Card Generator: HTML5 Canvas (export PNG/download)       │
│  - Zero GPU Server · Zero API Key · Zero Data Upload        │
└─────────────────────────────────────────────────────────────┘
```

### Estimasi Unit Economics (untuk Writeup)
- **Hosting (Vercel / Cloudflare Pages / GitHub Pages):** \$0/bulan (tier gratis mencakup ratusan GB bandwidth).
- **Inference Server / GPU:** \$0 per 1.000 user (100% dijalankan di browser pengguna).
- **Potensi Dana Terkumpul (asumsi konservatif):**
  - Jika dari 1.000 pengunjung, 5% mengklik/berdonasi rata-rata \$2 → **\$100 / 1.000 user**.
  - Bahkan dengan konversi 1% (\$2) → **\$20 / 1.000 user** dengan biaya operasional mendekati **\$0** (margin sangat sehat untuk shelter).

---

## 3. Blueprint Kaggle Notebook (`notebook/pawlift_pipeline.ipynb`)
1. **Setup & Data Inspection:** Muat dataset starter PetFinder.my, cek missing values, distribusi target, potensi bias/leakage.
2. **Model A — Adoption Risk (Tabular + NLP):**
   - Feature engineering: usia, ras campuran/murni, ukuran, warna, status vaksin/steril, panjang deskripsi, *sentiment/keyword flags*, jumlah foto.
   - NLP ringan: `TF-IDF` (max 500–1.000 fitur) + `LogisticRegression` / `Ridge` (bobot mudah diekspor ke JSON!).
   - Tabular model: `LightGBM` (bisa diekspor ke JSON/ONNX) dibandingkan baseline sederhana.
   - Validasi: **5-Fold Stratified CV** (metrik: QWK, ROC-AUC untuk risiko lambat, Brier Score untuk kalibrasi probabilitas).
3. **Model B — Photo Appeal & Quality Scorer:**
   - Ekstraksi fitur kualitas gambar ringan (brightness, contrast, sharpness/Laplacian variance, color harmony, center-focus) + opsional fine-tune `MobileNetV3-Small` (quantized INT8 ONNX).
   - Validasi: RMSE & Spearman correlation + benchmark ukuran file & latensi di CPU/browser.
4. **Simulasi Dampak Penggalangan Dana:**
   - Bandingkan **Random Donation Allocation** vs **Risk-Weighted Allocation (PawLift)** terhadap estimasi pengurangan biaya rawat inap shelter.
5. **Export Artefak ke `app/public/models/`:**
   - Simpan bobot model ringan + scaler + metadata fitur tanpa API key apa pun.

---

## 4. Pemetaan ke Rubrik Penilaian (100 Poin)
| Kriteria | Bobot | Bukti Kuat di PawLift Studio |
| :--- | :---: | :--- |
| **Impact & Viability** | 30% | Dua jalur donasi: Sponsor-a-Day (berbasis urgensi) + \$2 Unlock HD Card; simulasi alokasi dana |
| **Data Science & Modeling** | 30% | 2 model tervalidasi (Tabular+NLP Risk & Photo Quality/Appeal), kalibrasi probabilitas, ablation |
| **Functionality & UX** | 20% | Demo live responsif, input baru langsung jalan, generate & download kartu PNG instan |
| **Cost-Efficiency** | 10% | 100% client-side, static hosting \$0, benchmark ukuran model & latensi |
| **Clarity & Presentation** | 10% | Writeup ≤1.500 kata jujur (termasuk limitasi) + video YouTube ≤3 menit jelas |

---

## 5. Rencana Kerja Bertahap (Checklist)
- [ ] **Langkah 1:** Unduh dataset dari tab *Data* di Kaggle ke folder `data/`
- [ ] **Langkah 2:** Buat & jalankan EDA + Baseline Model A (Tabular + NLP) di `notebook/`
- [ ] **Langkah 3:** Tambahkan fitur analisis foto (Model B) & ekspor artefak model ringan
- [ ] **Langkah 4:** Bangun MVP Web App di `app/` (Shelter Mode + Card Studio Mode)
- [ ] **Langkah 5:** Uji dengan input baru, audit limitasi & privasi (tanpa API key)
- [ ] **Langkah 6:** Deploy gratis ke Vercel / Cloudflare Pages / GitHub Pages
- [ ] **Langkah 7:** Tulis Writeup (≤1.500 kata) & rekam video demo YouTube (≤3 menit)

---

## 6. Outline Video Walkthrough (≤ 3 Menit)
- **0:00 – 0:25:** Masalah nyata shelter & kenapa tombol "Donate Now" biasa kurang efektif.
- **0:25 – 1:15:** Demo live **Shelter Mode** (input profil hewan → Skor Risiko → Rekomendasi perbaikan → Sponsor-a-Day).
- **1:15 – 2:05:** Demo live **Card Studio Mode** (upload foto → Photo Appeal Score → Kartu HD siap share).
- **2:05 – 2:40:** Ringkasan **ML & Validasi** (dari Kaggle Notebook) + **Biaya ~\$0/1.000 user**.
- **2:40 – 3:00:** Dampak ke depan & link live demo.
