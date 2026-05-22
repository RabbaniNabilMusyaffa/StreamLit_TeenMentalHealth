import streamlit as st
import pandas as pd
import numpy as np
import joblib, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from style import GLOBAL_CSS, SIDEBAR_NAV, page_header, BG, BG2, BG3, BORDER, TEXT, MUTED, ACCENT, DANGER, SUCCESS

st.set_page_config(page_title="Prediksi — MindScan", page_icon="🔍", layout="wide")
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
st.sidebar.markdown(SIDEBAR_NAV, unsafe_allow_html=True)

GENDER_MAP   = {"Female":0,"Male":1}
PLATFORM_MAP = {"Both":0,"Instagram":1,"TikTok":2}
INTERACT_MAP = {"High":0,"Low":1,"Medium":2}
FEAT_ORDER   = ["age","gender","daily_social_media_hours","platform_usage",
                "sleep_hours","screen_time_before_sleep","academic_performance",
                "physical_activity","social_interaction_level",
                "stress_level","anxiety_level","addiction_level"]
CLUSTER_FEATS = ["daily_social_media_hours","sleep_hours","stress_level",
                  "anxiety_level","addiction_level","screen_time_before_sleep",
                  "physical_activity","academic_performance"]

@st.cache_resource
def load_models():
    mdir = "model"
    try:
        clf    = joblib.load(os.path.join(mdir,"best_classifier.pkl"))
        scaler = joblib.load(os.path.join(mdir,"scaler.pkl"))
        km     = joblib.load(os.path.join(mdir,"kmeans.pkl"))
        sc_cl  = joblib.load(os.path.join(mdir,"scaler_cluster.pkl"))
        return clf, scaler, km, sc_cl, True
    except: return None,None,None,None,False

clf, scaler, km, sc_cl, ok = load_models()

st.markdown(page_header("🔍","Prediksi & Analisis",
    "Masukkan profil remaja untuk mendeteksi risiko depresi dan kelompok perilaku"),
    unsafe_allow_html=True)

if not ok:
    st.error("Model tidak ditemukan. Pastikan folder model/ ada dan notebook sudah dijalankan.")
    st.stop()

col_form, col_result = st.columns([1,1], gap="large")

with col_form:
    st.markdown(f"<p style='color:{TEXT}; font-weight:600; margin-bottom:0.75rem;'>Input Profil Remaja</p>",
                unsafe_allow_html=True)
    with st.form("pred_form"):
        c1, c2 = st.columns(2)
        with c1:
            age      = st.slider("Usia", 13, 19, 16)
            gender   = st.selectbox("Gender", ["Male","Female"])
            platform = st.selectbox("Platform Utama", ["Instagram","TikTok","Both"])
            social   = st.selectbox("Interaksi Sosial", ["Low","Medium","High"])
        with c2:
            social_hours = st.slider("Jam Medsos/Hari", 1.0, 8.0, 4.0, 0.5)
            sleep        = st.slider("Jam Tidur/Malam", 4.0, 9.0, 7.0, 0.5)
            screen_sleep = st.slider("Screen Sebelum Tidur (jam)", 0.5, 3.0, 1.5, 0.5)
            gpa          = st.slider("GPA", 2.0, 4.0, 3.0, 0.1)
            physical     = st.slider("Aktivitas Fisik (jam/hari)", 0.0, 2.0, 1.0, 0.5)

        st.markdown(f"<p style='color:{MUTED}; font-size:0.85rem; margin:0.75rem 0 0.25rem;'>Skala Psikologis (1–10)</p>",
                    unsafe_allow_html=True)
        r1, r2, r3 = st.columns(3)
        stress    = r1.slider("Stres",         1, 10, 5)
        anxiety   = r2.slider("Kecemasan",     1, 10, 5)
        addiction = r3.slider("Adiksi Medsos", 1, 10, 5)

        submitted = st.form_submit_button("🔎  Analisis", use_container_width=True)

with col_result:
    st.markdown(f"<p style='color:{TEXT}; font-weight:600; margin-bottom:0.75rem;'>Hasil Analisis</p>",
                unsafe_allow_html=True)

    if not submitted:
        st.markdown(f"""
<div style="background:{BG2}; border:1px dashed {BORDER}; border-radius:10px;
            padding:3rem 1.5rem; text-align:center;">
    <div style="font-size:2.5rem; margin-bottom:0.75rem;">🧠</div>
    <div style="color:{MUTED}; font-size:0.9rem;">
        Isi form di sebelah kiri lalu klik <b style="color:{TEXT};">Analisis</b>
    </div>
</div>
""", unsafe_allow_html=True)
    else:
        X_input = pd.DataFrame([{
            "age": age, "gender": GENDER_MAP[gender],
            "daily_social_media_hours": social_hours,
            "platform_usage": PLATFORM_MAP[platform],
            "sleep_hours": sleep, "screen_time_before_sleep": screen_sleep,
            "academic_performance": gpa, "physical_activity": physical,
            "social_interaction_level": INTERACT_MAP[social],
            "stress_level": stress, "anxiety_level": anxiety,
            "addiction_level": addiction,
        }])[FEAT_ORDER]

        X_sc  = scaler.transform(X_input)
        pred  = clf.predict(X_sc)[0]
        proba = clf.predict_proba(X_sc)[0]

        X_cl = pd.DataFrame([{
            "daily_social_media_hours": social_hours, "sleep_hours": sleep,
            "stress_level": stress, "anxiety_level": anxiety,
            "addiction_level": addiction, "screen_time_before_sleep": screen_sleep,
            "physical_activity": physical, "academic_performance": gpa,
        }])[CLUSTER_FEATS]
        cluster_id = km.predict(sc_cl.transform(X_cl))[0]
        is_dep = (pred == 1)

        # Result card
        res_bg  = f"{DANGER}18"
        res_bdr = f"{DANGER}55"
        res_icon = "🚨"
        res_title = "BERISIKO DEPRESI"
        res_desc  = "Model mendeteksi indikator risiko depresi yang signifikan."
        res_color = DANGER
        if not is_dep:
            res_bg    = f"{SUCCESS}18"
            res_bdr   = f"{SUCCESS}55"
            res_icon  = "✅"
            res_title = "TIDAK BERISIKO"
            res_desc  = "Model tidak mendeteksi indikator risiko depresi."
            res_color = SUCCESS

        st.markdown(f"""
<div style="background:{res_bg}; border:1.5px solid {res_bdr}; border-radius:12px;
            padding:1.5rem; text-align:center; margin-bottom:1rem;">
    <div style="font-size:2rem; margin-bottom:0.5rem;">{res_icon}</div>
    <div style="font-size:1.3rem; font-weight:700; color:{res_color};
                letter-spacing:0.03em; margin-bottom:0.4rem;">{res_title}</div>
    <div style="color:{MUTED}; font-size:0.88rem;">{res_desc}</div>
</div>
""", unsafe_allow_html=True)

        # Probability
        c1, c2 = st.columns(2)
        c1.metric("Prob. Tidak Depresi", f"{proba[0]*100:.1f}%")
        c2.metric("Prob. Depresi", f"{proba[1]*100:.1f}%")

        # Prob bars
        p0, p1 = proba[0]*100, proba[1]*100
        st.markdown(f"""
<div style="background:{BG2}; border:1px solid {BORDER}; border-radius:10px;
            padding:0.9rem 1rem; margin:0.75rem 0;">
    <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
        <span style="font-size:0.8rem; color:{MUTED};">Tidak Depresi</span>
        <span style="font-size:0.8rem; color:{TEXT}; font-weight:600;">{p0:.1f}%</span>
    </div>
    <div style="background:{BG3}; border-radius:4px; height:7px; margin-bottom:10px;">
        <div style="background:#4f6ef7; height:7px; border-radius:4px; width:{p0:.1f}%;"></div>
    </div>
    <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
        <span style="font-size:0.8rem; color:{MUTED};">Depresi</span>
        <span style="font-size:0.8rem; color:{TEXT}; font-weight:600;">{p1:.1f}%</span>
    </div>
    <div style="background:{BG3}; border-radius:4px; height:7px;">
        <div style="background:{DANGER}; height:7px; border-radius:4px; width:{p1:.1f}%;"></div>
    </div>
</div>
""", unsafe_allow_html=True)

        # Cluster
        st.markdown(f"""
<div style="background:{BG2}; border:1px solid {BORDER}; border-left:3px solid {ACCENT};
            border-radius:10px; padding:0.8rem 1rem; margin-bottom:0.75rem;">
    <span style="color:{MUTED}; font-size:0.82rem;">Cluster Perilaku: </span>
    <span style="color:{TEXT}; font-weight:600;">Cluster {cluster_id}</span>
</div>
""", unsafe_allow_html=True)

        # Risk factors
        risks = []
        if stress    >= 7:    risks.append(f"😰 Stres tinggi ({stress}/10)")
        if anxiety   >= 7:    risks.append(f"😟 Kecemasan tinggi ({anxiety}/10)")
        if sleep     <= 5:    risks.append(f"😴 Kurang tidur ({sleep} jam)")
        if social_hours >= 6: risks.append(f"📲 Medsos berlebih ({social_hours} jam/hari)")
        if addiction >= 7:    risks.append(f"📵 Adiksi tinggi ({addiction}/10)")
        if physical  <= 0.3:  risks.append(f"🏃 Kurang aktif ({physical} jam/hari)")

        if risks:
            st.markdown(f"<p style='color:{TEXT}; font-weight:600; font-size:0.88rem;'>Faktor Risiko Teridentifikasi:</p>",
                        unsafe_allow_html=True)
            for r in risks:
                st.markdown(f"""
<div style="background:{BG2}; border:1px solid {BORDER}; border-radius:8px;
            padding:0.45rem 0.9rem; margin-bottom:0.4rem; color:{TEXT}; font-size:0.87rem;">
    {r}
</div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"<p style='color:{SUCCESS}; font-size:0.87rem;'>✅ Tidak ada faktor risiko signifikan.</p>",
                        unsafe_allow_html=True)

        with st.expander("📋 Detail Input"):
            items = {
                "Usia": age, "Gender": gender, "Platform": platform,
                "Jam Medsos": f"{social_hours} jam/hari",
                "Jam Tidur": f"{sleep} jam",
                "Screen Sebelum Tidur": f"{screen_sleep} jam",
                "GPA": gpa, "Aktivitas Fisik": f"{physical} jam/hari",
                "Interaksi Sosial": social,
                "Stres": f"{stress}/10",
                "Kecemasan": f"{anxiety}/10",
                "Adiksi": f"{addiction}/10",
            }
            for k, v in items.items():
                st.markdown(f"<span style='color:{MUTED};'>{k}:</span> <b style='color:{TEXT};'>{v}</b><br>",
                            unsafe_allow_html=True)

# ── Batch
st.markdown("---")
st.markdown(f"<h3 style='color:{TEXT};'>📂 Prediksi Batch</h3>", unsafe_allow_html=True)
st.markdown(f"<p style='color:{MUTED}; font-size:0.85rem;'>Upload CSV dengan kolom numerik sesuai FEAT_ORDER.</p>",
            unsafe_allow_html=True)
uploaded = st.file_uploader("Upload CSV", type=["csv"])
if uploaded:
    try:
        bdf = pd.read_csv(uploaded)
        missing = set(FEAT_ORDER) - set(bdf.columns)
        if missing:
            st.error(f"Kolom kurang: {missing}")
        else:
            Xb     = bdf[FEAT_ORDER]
            b_pred = clf.predict(scaler.transform(Xb))
            b_prob = clf.predict_proba(scaler.transform(Xb))
            b_cl   = km.predict(sc_cl.transform(bdf[CLUSTER_FEATS]))
            bdf["PREDIKSI"]     = ["Depresi" if p==1 else "Tidak Depresi" for p in b_pred]
            bdf["PROB_DEPRESI"] = b_prob[:,1].round(4)
            bdf["CLUSTER"]      = b_cl
            st.success(f"✅ {len(bdf)} data berhasil diprediksi")
            st.dataframe(bdf, use_container_width=True)
            st.download_button("⬇️ Download Hasil", bdf.to_csv(index=False).encode(),
                               "hasil_prediksi.csv","text/csv")
    except Exception as e:
        st.error(f"Error: {e}")
