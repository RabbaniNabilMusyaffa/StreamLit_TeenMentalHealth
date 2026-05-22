import streamlit as st
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from style import GLOBAL_CSS, SIDEBAR_NAV, page_header, BG, BG2, BG3, BORDER, TEXT, MUTED, ACCENT, DANGER, SUCCESS

st.set_page_config(page_title="About — MindScan", page_icon="📖", layout="wide")
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
st.sidebar.markdown(SIDEBAR_NAV, unsafe_allow_html=True)

st.markdown(page_header("📖","About",
    "Penjelasan metode, dataset, dan informasi proyek"), unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔬  Metode","🗃️  Dataset","📁  Proyek"])

def info_card(title, color, content):
    return f"""
<div style="background:{BG2}; border:1px solid {BORDER}; border-top:3px solid {color};
            border-radius:10px; padding:1.25rem; margin-bottom:0.9rem;">
    <div style="font-weight:700; color:{TEXT}; font-size:0.95rem; margin-bottom:0.6rem;">{title}</div>
    <div style="color:{MUTED}; font-size:0.87rem; line-height:1.8;">{content}</div>
</div>"""

# ══ TAB 1
with tab1:
    st.markdown(f"""
<div style="background:{BG2}; border:1px solid {BORDER}; border-radius:10px;
            padding:1.25rem; margin-bottom:1.25rem;">
    <div style="font-weight:700; color:{TEXT}; font-size:0.95rem; margin-bottom:0.5rem;">
        Framework: CRISP-DM
    </div>
    <p style="color:{MUTED}; font-size:0.88rem; line-height:1.8; margin:0;">
        <b style="color:{TEXT};">CRISP-DM</b> (Cross-Industry Standard Process for Data Mining)
        adalah framework standar industri dengan 6 fase iteratif: Business Understanding →
        Data Understanding → Data Preparation → Modeling → Evaluation → Deployment.
    </p>
</div>
""", unsafe_allow_html=True)

    phases = [
        ("🎯", "#a5b4fc", "Business Understanding",
         "Mendefinisikan tujuan: deteksi dini risiko depresi remaja berdasarkan pola penggunaan media sosial.",
         ["Rumusan masalah","Tujuan proyek","Justifikasi metode"]),
        ("📊", "#60a5fa", "Data Understanding",
         "Eksplorasi 1.200 data remaja usia 13–19 tahun: distribusi, korelasi, identifikasi class imbalance.",
         ["EDA visual","Analisis korelasi","Identifikasi imbalance"]),
        ("🔧", "#86efac", "Data Preparation",
         "Label encoding, stratified split, SMOTE (2.6%→50%), StandardScaler.",
         ["Label Encoding","Stratified Split","SMOTE","StandardScaler"]),
        ("🤖", "#fbbf24", "Modeling",
         "Melatih Random Forest, XGBoost, dan K-Means untuk klasifikasi dan segmentasi.",
         ["Random Forest","XGBoost","K-Means (k=9)"]),
        ("📈", "#f9a8d4", "Evaluation",
         "Evaluasi dengan Accuracy, F1, ROC-AUC, Confusion Matrix, Silhouette Score, dan SHAP.",
         ["Accuracy/F1/AUC","Confusion Matrix","Silhouette","SHAP"]),
        ("🌐", "#fb923c", "Deployment",
         "Implementasi model terbaik ke aplikasi web Streamlit multi-halaman.",
         ["Prediksi real-time","Batch prediction","Dashboard"]),
    ]
    for icon, clr, title, desc, tags in phases:
        tags_html = " ".join([
            f'<span style="background:{clr}22;color:{clr};border:1px solid {clr}44;'
            f'border-radius:5px;padding:2px 8px;font-size:0.75rem;font-weight:600;">{t}</span>'
            for t in tags
        ])
        st.markdown(f"""
<div style="display:flex;gap:1rem;align-items:flex-start;padding:0.9rem 1rem;
            background:{BG2};border-radius:10px;margin-bottom:0.6rem;
            border:1px solid {BORDER};border-left:3px solid {clr};">
    <div style="font-size:1.3rem; min-width:2rem; text-align:center;">{icon}</div>
    <div>
        <div style="font-weight:600;color:{TEXT};font-size:0.9rem;margin-bottom:0.3rem;">{title}</div>
        <div style="color:{MUTED};font-size:0.85rem;margin-bottom:0.5rem;">{desc}</div>
        <div>{tags_html}</div>
    </div>
</div>""", unsafe_allow_html=True)

    st.markdown("---")
    col_m1, col_m2 = st.columns(2, gap="large")

    with col_m1:
        st.markdown(info_card("🌳 Random Forest", "#4f6ef7", """
Random Forest membangun banyak decision tree secara paralel (bootstrap aggregating)
dan menggabungkan hasilnya via voting mayoritas.<br><br>
<b style="color:#c5c8d4;">Parameter:</b> n_estimators=200, max_depth=10,
class_weight='balanced', random_state=42
        """), unsafe_allow_html=True)

        st.markdown(info_card("🔴 SMOTE", DANGER, """
SMOTE (Synthetic Minority Over-sampling Technique) mengatasi class imbalance
dengan mensintesis data baru pada kelas minoritas — bukan duplikasi, tapi interpolasi.<br><br>
<b style="color:#c5c8d4;">Hasil:</b> Sebelum: 2.6% positif → Sesudah: 50% positif (960 train)
        """), unsafe_allow_html=True)

    with col_m2:
        st.markdown(info_card("⚡ XGBoost", "#f97316", """
XGBoost membangun tree secara sekuensial — setiap tree memperbaiki kesalahan sebelumnya
via gradient descent.<br><br>
<b style="color:#c5c8d4;">Parameter:</b> n_estimators=200, learning_rate=0.05,
max_depth=6, scale_pos_weight=neg/pos
        """), unsafe_allow_html=True)

        st.markdown(info_card("🔵 K-Means", ACCENT, """
K-Means mengelompokkan data ke dalam k cluster berdasarkan jarak Euclidean ke centroid,
meminimalkan inertia (jarak intra-cluster).<br><br>
<b style="color:#c5c8d4;">Hasil:</b> k=9 (Silhouette Score optimal),
Cluster 5 = kelompok paling berisiko (12.7% depresi)
        """), unsafe_allow_html=True)

# ══ TAB 2
with tab2:
    col_d1, col_d2 = st.columns(2, gap="large")
    with col_d1:
        st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Informasi Dataset</p>",
                    unsafe_allow_html=True)
        rows = [
            ("Nama",          "Social Media Impact on Teen Mental Health"),
            ("Sumber",        "Kaggle — algozee/teenager-menthal-healy"),
            ("Jumlah Data",   "1.200 baris"),
            ("Fitur",         "12 input + 1 target"),
            ("Target",        "depression_label (0/1)"),
            ("Missing Values","0 — dataset bersih"),
            ("Usia Subjek",   "13–19 tahun"),
            ("Distribusi",    "97.4% tidak depresi / 2.6% depresi"),
        ]
        table_rows = "".join([
            f'<tr><td style="padding:0.5rem 0.75rem;color:{MUTED};font-size:0.87rem;">{k}</td>'
            f'<td style="padding:0.5rem 0.75rem;color:{TEXT};font-weight:500;font-size:0.87rem;">{v}</td></tr>'
            for k, v in rows
        ])
        st.markdown(f"""
<div style="background:{BG2};border:1px solid {BORDER};border-radius:10px;overflow:hidden;">
    <table style="width:100%;border-collapse:collapse;">{table_rows}</table>
</div>""", unsafe_allow_html=True)

    with col_d2:
        st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Temuan Utama</p>",
                    unsafe_allow_html=True)
        findings = [
            (DANGER,   "Tidur",     "Remaja depresi tidur 1.7 jam lebih sedikit (4.76 vs 6.49 jam)"),
            ("#f97316","Medsos",    "Penggunaan medsos 2.2 jam/hari lebih banyak pada remaja depresi"),
            ("#fbbf24","Stres",     "Rata-rata stres: 8.48 (depresi) vs 5.37 (tidak depresi)"),
            (ACCENT,   "Kecemasan", "Rata-rata anxiety: 8.61 (depresi) vs 5.56 (tidak depresi)"),
            ("#a78bfa","Cluster 5", "Kelompok paling berisiko: stres & kecemasan ekstrem (12.7%)"),
            (SUCCESS,  "SMOTE",     "SMOTE meningkatkan recall kelas depresi secara signifikan"),
        ]
        for clr, label, text in findings:
            st.markdown(f"""
<div style="display:flex;gap:0.75rem;align-items:flex-start;padding:0.55rem 0;
            border-bottom:1px solid {BORDER};">
    <span style="background:{clr}22;color:{clr};border-radius:5px;padding:2px 8px;
                 font-size:0.75rem;font-weight:700;white-space:nowrap;">{label}</span>
    <span style="color:{MUTED};font-size:0.86rem;line-height:1.6;">{text}</span>
</div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.warning("""⚠️ **Keterbatasan:** Dataset ini bersifat synthetic/simulasi untuk tujuan pembelajaran.
Model **tidak boleh** digunakan untuk diagnosis klinis.""")

# ══ TAB 3
with tab3:
    col_p1, col_p2 = st.columns(2, gap="large")

    with col_p1:
        st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Informasi Proyek</p>",
                    unsafe_allow_html=True)
        proj_rows = [
            ("Mata Kuliah", "Data Mining"),
            ("Tugas",       "Ujian Akhir Semester (UAS)"),
            ("Framework",   "CRISP-DM"),
            ("Metode 1",    "Classification (RF + XGBoost)"),
            ("Metode 2",    "Clustering (K-Means)"),
            ("Bonus",       "SHAP Explainable AI"),
            ("Best Model",  "XGBoost (F1 = 1.0000)"),
            ("Cluster",     "k = 9"),
        ]
        table_rows = "".join([
            f'<tr><td style="padding:0.5rem 0.75rem;color:{MUTED};font-size:0.87rem;">{k}</td>'
            f'<td style="padding:0.5rem 0.75rem;color:{TEXT};font-weight:500;font-size:0.87rem;">{v}</td></tr>'
            for k, v in proj_rows
        ])
        st.markdown(f"""
<div style="background:{BG2};border:1px solid {BORDER};border-radius:10px;overflow:hidden;margin-bottom:1rem;">
    <table style="width:100%;border-collapse:collapse;">{table_rows}</table>
</div>""", unsafe_allow_html=True)

        st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Cara Menjalankan</p>",
                    unsafe_allow_html=True)
        st.code("""# 1. Install dependencies
pip install -r requirements.txt

# 2. Jalankan notebook → hasilkan model/
# (Run All cells di Colab)

# 3. Susun folder:
# Teen_Mental_Health_Dataset.csv  ← root
# model/                          ← root
# teen_app/Home.py                ← Home

# 4. Jalankan dari root
streamlit run teen_app/Home.py""", language="bash")

    with col_p2:
        st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Struktur Folder</p>",
                    unsafe_allow_html=True)
        st.code("""UAS_DataMining_TeenMentalHealth/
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
├── teen_app/
│   ├── Home.py
│   ├── style.py
│   ├── requirements.txt
│   └── pages/
│       ├── 1_Dataset_Overview.py
│       ├── 2_Prediksi.py
│       ├── 3_Visualisasi.py
│       └── 4_About.py
│
├── laporan/laporan.pdf
├── requirements.txt
└── README.md""", language="text")
