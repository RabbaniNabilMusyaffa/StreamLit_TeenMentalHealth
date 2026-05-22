# 🧠 MindScan — Social Media Impact on Teen Mental Health

> UAS Data Mining | CRISP-DM | Classification + Clustering

---

## 📌 Deskripsi Proyek

Sistem prediksi risiko depresi remaja berbasis pola penggunaan media sosial menggunakan teknik Data Mining. Dataset berisi 1.200 data remaja usia 13–19 tahun dengan 12 fitur perilaku digital dan kesehatan mental.

**Metode:**
- **Classification**: Random Forest & XGBoost + SMOTE (handling class imbalance)
- **Clustering**: K-Means (k=9) untuk segmentasi perilaku digital
- **Explainable AI**: SHAP *(bonus)*

---

## 🗂️ Struktur Folder

```
UAS_DataMining_TeenMentalHealth/
│
├── dataset/
│   └── Teen_Mental_Health_Dataset.csv
│
├── notebook/
│   └── UAS_DataMining_TeenMentalHealth.ipynb
│
├── model/
│   ├── best_classifier.pkl
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   ├── scaler.pkl
│   ├── label_encoders.pkl
│   ├── kmeans.pkl
│   └── scaler_cluster.pkl
│
├── app/
│   ├── app.py
│   ├── style.py
│   ├── requirements.txt
│   └── pages/
│       ├── 1_Dataset_Overview.py
│       ├── 2_Prediksi.py
│       ├── 3_Visualisasi.py
│       └── 4_About.py
│
├── laporan/
│   └── laporan.pdf
│
├── requirements.txt
└── README.md
```

---

## 🚀 Cara Menjalankan

### 1. Clone / Download project

```bash
git clone <repository-url>
cd UAS_DataMining_TeenMentalHealth
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Jalankan Notebook

Buka dan jalankan `notebook/UAS_DataMining_TeenMentalHealth.ipynb` untuk menghasilkan file model di folder `model/`.

> **Di Google Colab:** Upload `Teen_Mental_Health_Dataset.csv` ke Google Drive, mount drive, lalu run all cells.

### 4. Susun file

Pastikan struktur folder seperti di atas, dengan `Teen_Mental_Health_Dataset.csv` dan folder `model/` berada **satu level di atas** folder `app/`:

```
root/
├── Teen_Mental_Health_Dataset.csv
├── model/
└── app/
    ├── app.py
    └── ...
```

### 5. Jalankan Streamlit

```bash
# Dari folder root (bukan dari dalam app/)
streamlit run app/app.py
```

---

## 📊 Hasil Model

| Model | Accuracy | F1-Score | ROC-AUC |
|-------|----------|----------|---------|
| Random Forest | ~1.0 | ~1.0 | ~1.0 |
| XGBoost | 1.0 | 1.0 | 1.0 |

**Clustering:** K-Means k=9, Cluster 5 memiliki tingkat depresi tertinggi (12.7%)

---

## 👥 Anggota Kelompok

| Nama | NIM |
|------|-----|
| Nama Anggota 1 | 00000000000 |
| Nama Anggota 2 | 00000000000 |
| Nama Anggota 3 | 00000000000 |

---

## 📚 Referensi

- Dataset: [Kaggle — algozee/teenager-menthal-healy](https://www.kaggle.com/datasets/algozee/teenager-menthal-healy)
- SMOTE: Chawla et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique
- SHAP: Lundberg & Lee (2017). A Unified Approach to Interpreting Model Predictions
