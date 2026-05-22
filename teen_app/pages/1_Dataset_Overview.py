import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from style import GLOBAL_CSS, SIDEBAR_NAV, page_header, BG, BG2, BG3, BORDER, TEXT, MUTED, ACCENT

st.set_page_config(page_title="Dataset — MindScan", page_icon="📊", layout="wide")
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
st.sidebar.markdown(SIDEBAR_NAV, unsafe_allow_html=True)

@st.cache_data
def load():
    try: return pd.read_csv("Teen_Mental_Health_Dataset.csv")
    except: st.error("File Teen_Mental_Health_Dataset.csv tidak ditemukan."); return None

df = load()
if df is None: st.stop()

st.markdown(page_header("📊","Dataset Overview",
    "Eksplorasi dataset Social Media Impact on Teen Mental Health"), unsafe_allow_html=True)

c1,c2,c3,c4,c5,c6 = st.columns(6)
c1.metric("Total Data",     "1,200")
c2.metric("Jumlah Fitur",   "12")
c3.metric("Target",         "Depression Label")
c4.metric("Tidak Depresi",  "1,169", "97.4%")
c5.metric("Depresi",        "31",    "2.6%")
c6.metric("Missing Values", "0",     "✅ Bersih")

st.markdown("---")
tab1, tab2, tab3 = st.tabs(["📋  Info Dataset", "📈  Statistik", "🔍  Visualisasi EDA"])

# matplotlib dark helper
def dark_fig(w=11, h=4.5, ncols=1, nrows=1, **kw):
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h), facecolor=BG, **kw)
    if nrows == 1 and ncols == 1:
        axes = [axes]
    flat = [axes] if not hasattr(axes, '__iter__') else list(np.array(axes).flatten())
    for ax in flat:
        ax.set_facecolor(BG2)
        ax.tick_params(colors=MUTED)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.title.set_color(TEXT)
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)
    return fig, flat

# ── TAB 1 (SUDAH DIRAPIKAN TATA LETAKNYA)
with tab1:
    # 1. Mengubah rasio agar Deskripsi Fitur lebih leluasa (1.2 : 0.8)
    col_a, col_b = st.columns([1.2, 0.8], gap="large")
    
    with col_a:
        st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Deskripsi Fitur</p>",
                    unsafe_allow_html=True)
        info = {
            "age":                      ["int",   "Usia remaja (13–19 tahun)"],
            "gender":                   ["cat",   "Jenis kelamin (male/female)"],
            "daily_social_media_hours": ["float", "Jam/hari penggunaan media sosial"],
            "platform_usage":           ["cat",   "Platform (Instagram/TikTok/Both)"],
            "sleep_hours":              ["float", "Rata-rata jam tidur per malam"],
            "screen_time_before_sleep": ["float", "Jam layar sebelum tidur"],
            "academic_performance":     ["float", "GPA (2.0–4.0)"],
            "physical_activity":        ["float", "Jam olahraga per hari"],
            "social_interaction_level": ["cat",   "Tingkat interaksi (low/med/high)"],
            "stress_level":             ["int",   "Skala stres (1–10)"],
            "anxiety_level":            ["int",   "Skala kecemasan (1–10)"],
            "addiction_level":          ["int",   "Kecanduan media sosial (1–10)"],
            "depression_label":         ["int",   "Target: 0=Tidak Depresi, 1=Depresi ⭐"],
        }
        info_df = pd.DataFrame(info, index=["Tipe","Deskripsi"]).T
        info_df.index.name = "Fitur"
        
        # Menggunakan reset_index() & hide_index=True agar bersih tanpa kolom indeks abu-abu
        st.dataframe(info_df.reset_index(), use_container_width=True, height=435, hide_index=True)

    with col_b:
        st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>⚠️ Class Imbalance</p>",
                    unsafe_allow_html=True)
        st.warning("""**Class imbalance ekstrem:** hanya 31 dari 1.200 data (2.58%) berlabel depresi.

Tanpa penanganan, model naif mendapat akurasi semu **97.4%** hanya dengan selalu prediksi "tidak depresi".

**Solusi:** SMOTE mensintesis data minoritas → distribusi training menjadi **50:50**.""")

    # 2. Mengeluarkan Sample Data dari kolom (Full Width di bagian bawah)
    st.markdown("---")
    st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>📋 Sample Data</p>",
                unsafe_allow_html=True)
    # hide_index=True digunakan agar baris indeks acak dari .sample() tidak muncul
    st.dataframe(df.sample(8, random_state=1), use_container_width=True, hide_index=True)

# ── TAB 2
with tab2:
    st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Statistik Deskriptif</p>",
                unsafe_allow_html=True)
    st.dataframe(df.describe().round(3).T, use_container_width=True)

    st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Distribusi per Fitur Kategorikal</p>",
                unsafe_allow_html=True)
    cat = st.selectbox("Pilih fitur:", ["gender","platform_usage","social_interaction_level"])
    ct  = pd.crosstab(df[cat], df['depression_label'])
    ct.columns = ["Tidak Depresi (0)","Depresi (1)"]
    st.dataframe(ct, use_container_width=True)

# ── TAB 3
with tab3:
    # 1. Label distribution
    st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Distribusi Target</p>",
                unsafe_allow_html=True)
    fig, axes = dark_fig(w=10, h=3.5, ncols=2)
    counts = df['depression_label'].value_counts().sort_index()
    bars = axes[0].bar(["Tidak Depresi","Depresi"], counts.values,
                        color=["#4f6ef7","#ef4444"], edgecolor=BG, width=0.45, linewidth=2)
    axes[0].set_title("Jumlah per Kelas", fontweight="bold")
    axes[0].set_ylabel("Jumlah Data", color=MUTED)
    for bar, val in zip(bars, counts.values):
        axes[0].text(bar.get_x()+bar.get_width()/2, val+8, str(val),
                     ha="center", fontweight="bold", color=TEXT, fontsize=11)
    wedges, texts, autotexts = axes[1].pie(
        counts.values, autopct="%1.1f%%",
        colors=["#4f6ef7","#ef4444"],
        labels=["Tidak Depresi","Depresi"],
        startangle=90, wedgeprops={"edgecolor":BG,"linewidth":2})
    for t in texts + autotexts:
        t.set_color(TEXT)
    axes[1].set_title("Proporsi Kelas", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # 2. Histograms
    st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Distribusi Fitur Numerik</p>",
                unsafe_allow_html=True)
    num_feats = ["daily_social_media_hours","sleep_hours","stress_level",
                  "anxiety_level","addiction_level","screen_time_before_sleep",
                  "academic_performance","physical_activity"]
    pal = ["#4f6ef7","#22c55e","#ef4444","#f59e0b","#a78bfa","#06b6d4","#f97316","#84cc16"]
    fig, axes = dark_fig(w=15, h=6, ncols=4, nrows=2)
    for i, (feat, clr) in enumerate(zip(num_feats, pal)):
        axes[i].hist(df[feat], bins=20, color=clr, edgecolor=BG, alpha=0.9)
        axes[i].axvline(df[feat].mean(), color="white", linestyle="--", lw=1.5)
        axes[i].set_title(feat.replace("_"," ").title(), fontweight="bold", fontsize=9)
    fig.suptitle("Distribusi Fitur Numerik (garis putus = mean)", fontsize=11,
                  fontweight="bold", color=TEXT)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # 3. Comparison bar
    st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Perbandingan Mean: Depresi vs Tidak Depresi</p>",
                unsafe_allow_html=True)
    group = df.groupby("depression_label")[num_feats].mean().T
    group.columns = ["Tidak Depresi","Depresi"]
    x = np.arange(len(group)); w = 0.35
    fig, axes = dark_fig(w=13, h=4.5)
    axes[0].bar(x-w/2, group["Tidak Depresi"], w, label="Tidak Depresi",
                 color="#4f6ef7", edgecolor=BG)
    axes[0].bar(x+w/2, group["Depresi"],       w, label="Depresi",
                 color="#ef4444", edgecolor=BG)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f.replace("_"," ") for f in group.index],
                             rotation=30, ha="right", fontsize=9, color=MUTED)
    axes[0].set_title("Perbandingan Rata-rata Fitur", fontweight="bold")
    axes[0].set_ylabel("Nilai Rata-rata", color=MUTED)
    leg = axes[0].legend(fontsize=10)
    for text in leg.get_texts(): text.set_color(TEXT)
    axes[0].grid(axis="y", alpha=0.2, color=BORDER)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # 4. Boxplots
    st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Boxplot Fitur Kunci vs Depression Label</p>",
                unsafe_allow_html=True)
    top = ["stress_level","anxiety_level","daily_social_media_hours","sleep_hours"]
    fig, axes = dark_fig(w=14, h=4.5, ncols=4)
    for ax, feat in zip(axes, top):
        d0 = df[df["depression_label"]==0][feat]
        d1 = df[df["depression_label"]==1][feat]
        bp = ax.boxplot([d0, d1], patch_artist=True,
                         medianprops=dict(color="white", lw=2.5),
                         whiskerprops=dict(color=MUTED),
                         capprops=dict(color=MUTED),
                         flierprops=dict(markerfacecolor=MUTED, markersize=4))
        bp["boxes"][0].set_facecolor("#4f6ef7")
        bp["boxes"][1].set_facecolor("#ef4444")
        ax.set_xticklabels(["Tidak\nDepresi","Depresi"], fontsize=9, color=MUTED)
        ax.set_title(feat.replace("_"," ").title(), fontweight="bold", fontsize=9)
        ax.grid(axis="y", alpha=0.2, color=BORDER)
    fig.suptitle("Boxplot Fitur Kunci", fontsize=11, fontweight="bold", color=TEXT)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # 5. Heatmap
    st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Heatmap Korelasi</p>",
                unsafe_allow_html=True)
    num_all = ["age","daily_social_media_hours","sleep_hours","screen_time_before_sleep",
               "academic_performance","physical_activity","stress_level",
               "anxiety_level","addiction_level","depression_label"]
    corr = df[num_all].corr()
    fig, axes = dark_fig(w=10, h=7)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", mask=mask,
                vmin=-1, vmax=1, linewidths=0.5, square=True,
                annot_kws={"size":8, "color":"white"},
                linecolor=BG, ax=axes[0])
    axes[0].set_title("Heatmap Korelasi", fontweight="bold")
    axes[0].tick_params(colors=MUTED, labelsize=8)
    plt.tight_layout()
    st.pyplot(fig); plt.close()