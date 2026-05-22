import streamlit as st
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from style import GLOBAL_CSS, SIDEBAR_NAV, BG, BG2, BG3, BORDER, TEXT, MUTED, ACCENT

st.set_page_config(
    page_title="MindScan — Teen Mental Health",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
st.sidebar.markdown(SIDEBAR_NAV, unsafe_allow_html=True)

# ── Hero
st.markdown(f"""
<div style="background:{BG2}; border:1px solid {BORDER}; border-radius:14px;
            padding:2.5rem 2rem; margin-bottom:1.5rem;">
    <div style="font-size:0.72rem; color:{MUTED}; letter-spacing:0.1em;
                text-transform:uppercase; margin-bottom:0.75rem;">
        UAS Data Mining · CRISP-DM
    </div>
    <h1 style="font-size:2.2rem; font-weight:700; color:{TEXT};
               line-height:1.2; margin:0 0 0.75rem;">
        Social Media &amp; Teen Mental Health
    </h1>
    <p style="color:{MUTED}; font-size:0.95rem; max-width:520px;
              line-height:1.7; margin:0 0 1.5rem;">
        Sistem prediksi risiko depresi remaja berdasarkan pola penggunaan media sosial
        menggunakan <b style="color:#a5b4fc;">XGBoost</b>,
        <b style="color:#a5b4fc;">Random Forest</b>, dan
        <b style="color:#a5b4fc;">K-Means Clustering</b>.
    </p>
    <div style="display:flex; gap:1rem; flex-wrap:wrap;">
""" + "".join([
    f'<div style="background:{BG3}; border:1px solid {BORDER};'
    f'border-radius:8px; padding:0.65rem 1.25rem; text-align:center;">'
    f'<div style="font-size:1.4rem; font-weight:700; color:{c};">{v}</div>'
    f'<div style="font-size:0.72rem; color:{MUTED}; text-transform:uppercase;'
    f'letter-spacing:0.06em; margin-top:2px;">{l}</div></div>'
    for v, l, c in [
        ("1,200", "Data Remaja", TEXT),
        ("100%",  "F1 XGBoost",  "#a5b4fc"),
        ("k=9",   "Cluster",     "#86efac"),
        ("12",    "Fitur",       "#fca5a5"),
    ]
]) + """
    </div>
</div>
""", unsafe_allow_html=True)

# ── Metrics
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Data",    "1,200 remaja")
c2.metric("Akurasi Model", "100%", "XGBoost")
c3.metric("Metode",        "2", "Klasifikasi + Clustering")
c4.metric("Fitur Input",   "12 fitur")

st.markdown("---")

col_l, col_r = st.columns([3, 2], gap="large")

with col_l:
    st.markdown(f"<h3 style='color:{TEXT};'>🎯 Tentang Proyek</h3>", unsafe_allow_html=True)
    st.markdown(f"""
<div style="background:{BG2}; border:1px solid {BORDER}; border-radius:10px;
            padding:1.25rem; color:{TEXT}; font-size:0.92rem; line-height:1.8;">
    Platform seperti <b>Instagram</b> dan <b>TikTok</b> telah menjadi bagian tak terpisahkan
    dari kehidupan remaja usia 13–19 tahun. Penggunaan berlebihan berkorelasi dengan gangguan
    tidur, kecemasan, dan depresi.<br><br>
    Proyek ini membangun sistem deteksi dini berbasis <b>Data Mining</b> untuk mengidentifikasi
    remaja yang berisiko depresi — sekaligus mengelompokkan pola perilaku digital mereka
    untuk rekomendasi intervensi yang lebih terarah.
</div>
""", unsafe_allow_html=True)

    st.markdown(f"<h3 style='color:{TEXT}; margin-top:1.25rem;'>🔬 Alur CRISP-DM</h3>",
                unsafe_allow_html=True)
    phases = [
        ("Business Understanding", "Rumusan masalah: deteksi dini depresi remaja dari pola digital"),
        ("Data Understanding",     "EDA 1.200 data, 12 fitur, identifikasi class imbalance"),
        ("Data Preparation",       "Label Encoding, Stratified Split, SMOTE, StandardScaler"),
        ("Modeling",               "Random Forest + XGBoost + K-Means (k=9)"),
        ("Evaluation",             "Accuracy, F1, ROC-AUC, Silhouette Score, SHAP"),
        ("Deployment",             "Aplikasi web interaktif Streamlit"),
    ]
    for i, (title, desc) in enumerate(phases, 1):
        st.markdown(f"""
<div style="display:flex; gap:0.9rem; align-items:flex-start;
            padding:0.6rem 0; border-bottom:1px solid {BORDER};">
    <div style="min-width:24px; height:24px; background:{ACCENT}22; border-radius:6px;
                display:flex; align-items:center; justify-content:center;
                font-size:0.72rem; font-weight:700; color:{ACCENT};">
        {i:02d}
    </div>
    <div>
        <span style="font-weight:600; color:{TEXT}; font-size:0.9rem;">{title}</span>
        <span style="color:{MUTED}; font-size:0.85rem;"> — {desc}</span>
    </div>
</div>""", unsafe_allow_html=True)

with col_r:
    st.markdown(f"<h3 style='color:{TEXT};'>👥 Anggota Kelompok</h3>", unsafe_allow_html=True)
    for init, name, nim in [
        ("A", "Ahmad Rifky Rabbani", "NIM: 24051214096"),
        ("B", "Rabbani Nabil Musyaffa", "NIM: 24051214097"),
    ]:
        st.markdown(f"""
<div style="display:flex; align-items:center; gap:0.9rem; padding:0.9rem 1rem;
            background:{BG2}; border-radius:10px; margin-bottom:0.6rem;
            border:1px solid {BORDER};">
    <div style="width:40px; height:40px; background:{ACCENT}22; border-radius:8px;
                display:flex; align-items:center; justify-content:center;
                font-weight:700; color:{ACCENT}; font-size:1rem;">
        {init}
    </div>
    <div>
        <div style="font-weight:600; color:{TEXT}; font-size:0.9rem;">{name}</div>
        <div style="color:{MUTED}; font-size:0.82rem;">{nim}</div>
    </div>
</div>""", unsafe_allow_html=True)

    st.markdown(f"<h3 style='color:{TEXT}; margin-top:1rem;'>🛠️ Tech Stack</h3>",
                unsafe_allow_html=True)
    techs = ["Python 3.12","Scikit-learn","XGBoost","SMOTE","K-Means","SHAP","Streamlit","Pandas"]
    badges = "".join([
        f'<span style="display:inline-block; background:{BG3}; color:{TEXT};'
        f'border:1px solid {BORDER}; border-radius:6px; padding:3px 10px;'
        f'font-size:0.78rem; margin:2px 2px 2px 0; font-weight:500;">{t}</span>'
        for t in techs
    ])
    st.markdown(f'<div style="line-height:2.2;">{badges}</div>', unsafe_allow_html=True)

st.markdown("---")
st.markdown(f"""
<div style="text-align:center; color:{MUTED}; font-size:0.8rem; padding:0.5rem 0;">
    UAS Data Mining · Social Media Impact on Teen Mental Health · CRISP-DM
</div>
""", unsafe_allow_html=True)
