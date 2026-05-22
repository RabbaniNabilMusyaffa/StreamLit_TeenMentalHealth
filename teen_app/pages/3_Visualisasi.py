import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from style import GLOBAL_CSS, SIDEBAR_NAV, page_header, BG, BG2, BG3, BORDER, TEXT, MUTED, ACCENT, DANGER, SUCCESS
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, roc_auc_score, roc_curve,
                              confusion_matrix, precision_score, recall_score, f1_score)

st.set_page_config(page_title="Visualisasi — MindScan", page_icon="📈", layout="wide")
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
st.sidebar.markdown(SIDEBAR_NAV, unsafe_allow_html=True)

@st.cache_data
def load_data():
    try: return pd.read_csv("Teen_Mental_Health_Dataset.csv")
    except: return None

@st.cache_resource
def load_models():
    mdir = "model"
    try:
        rf     = joblib.load(os.path.join(mdir,"random_forest.pkl"))
        xgb    = joblib.load(os.path.join(mdir,"xgboost.pkl")) if os.path.exists(os.path.join(mdir,"xgboost.pkl")) else None
        scaler = joblib.load(os.path.join(mdir,"scaler.pkl"))
        km     = joblib.load(os.path.join(mdir,"kmeans.pkl"))
        sc_cl  = joblib.load(os.path.join(mdir,"scaler_cluster.pkl"))
        return rf, xgb, scaler, km, sc_cl, True
    except: return None,None,None,None,None,False

df = load_data()
rf, xgb, scaler, km, sc_cl, ok = load_models()

st.markdown(page_header("📈","Visualisasi Hasil",
    "Evaluasi model klasifikasi, analisis cluster, dan feature importance"), unsafe_allow_html=True)

if not ok or df is None:
    st.error("Data atau model tidak ditemukan."); st.stop()

def dark_fig(w=11, h=4.5, ncols=1, nrows=1, **kw):
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h), facecolor=BG, **kw)
    flat = [axes] if (nrows==1 and ncols==1) else list(np.array(axes).flatten())
    for ax in flat:
        ax.set_facecolor(BG2)
        ax.tick_params(colors=MUTED)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.title.set_color(TEXT)
        for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
    return fig, flat

@st.cache_data
def prep_test(df):
    from imblearn.over_sampling import SMOTE
    from sklearn.model_selection import train_test_split
    md = df.copy()
    for col, mp in [('gender',{'female':0,'male':1}),
                     ('platform_usage',{'Both':0,'Instagram':1,'TikTok':2}),
                     ('social_interaction_level',{'high':0,'low':1,'medium':2})]:
        md[col] = md[col].map(mp)
    feats = ['age','gender','daily_social_media_hours','platform_usage','sleep_hours',
             'screen_time_before_sleep','academic_performance','physical_activity',
             'social_interaction_level','stress_level','anxiety_level','addiction_level']
    X = md[feats]; y = md['depression_label']
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    return Xtr,Xte,ytr,yte,feats

X_train,X_test,y_train,y_test,feat_cols = prep_test(df)

@st.cache_data
def get_smote(Xtr, ytr):
    from imblearn.over_sampling import SMOTE
    sm = SMOTE(random_state=42, k_neighbors=5)
    return sm.fit_resample(scaler.transform(Xtr), ytr)

X_tr_sm, y_tr_sm = get_smote(X_train, y_train)
X_te_sc = scaler.transform(X_test)

pred_rf   = rf.predict(X_te_sc)
proba_rf  = rf.predict_proba(X_te_sc)[:,1]
pred_xgb  = xgb.predict(X_te_sc) if xgb else None
proba_xgb = xgb.predict_proba(X_te_sc)[:,1] if xgb else None

CLUSTER_FEATS = ['daily_social_media_hours','sleep_hours','stress_level',
                  'anxiety_level','addiction_level','screen_time_before_sleep',
                  'physical_activity','academic_performance']
md_full = df.copy()
for col, mp in [('gender',{'female':0,'male':1}),
                 ('platform_usage',{'Both':0,'Instagram':1,'TikTok':2}),
                 ('social_interaction_level',{'high':0,'low':1,'medium':2})]:
    md_full[col] = md_full[col].map(mp)
X_cl_all = sc_cl.transform(md_full[CLUSTER_FEATS])
md_full['cluster'] = km.predict(X_cl_all)

# Metrics
c1,c2,c3,c4,c5 = st.columns(5)
c1.metric("RF Accuracy",  f"{accuracy_score(y_test,pred_rf)*100:.2f}%")
c2.metric("RF F1-Score",  f"{f1_score(y_test,pred_rf,zero_division=0)*100:.2f}%")
c3.metric("RF ROC-AUC",   f"{roc_auc_score(y_test,proba_rf)*100:.2f}%")
if pred_xgb is not None:
    c4.metric("XGB Accuracy", f"{accuracy_score(y_test,pred_xgb)*100:.2f}%")
    c5.metric("XGB F1",       f"{f1_score(y_test,pred_xgb,zero_division=0)*100:.2f}%")

st.markdown("---")
tab1,tab2,tab3,tab4 = st.tabs(["🎯  Klasifikasi","🌐  Clustering","🌳  Feature Importance","💡  SHAP"])

# ══ TAB 1
with tab1:
    col_cm, col_roc = st.columns(2, gap="large")
    with col_cm:
        st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Confusion Matrix</p>", unsafe_allow_html=True)
        n = 2 if pred_xgb is not None else 1
        fig, axes = dark_fig(w=12 if n==2 else 6, h=5, ncols=n)
        for ax, (name, preds, cmap) in zip(axes,[
            ('Random Forest', pred_rf, 'Blues'),
            ('XGBoost', pred_xgb, 'Oranges')][:n]):
            cm = confusion_matrix(y_test, preds)
            sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, ax=ax,
                        xticklabels=['Tidak Dep','Depresi'],
                        yticklabels=['Tidak Dep','Depresi'],
                        linewidths=2, linecolor=BG,
                        annot_kws={'size':14,'weight':'bold','color':'white'})
            ax.set_title(name, fontweight='bold')
            ax.set_xlabel('Predicted', color=MUTED)
            ax.set_ylabel('True', color=MUTED)
            ax.tick_params(colors=MUTED)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with col_roc:
        st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>ROC Curve</p>", unsafe_allow_html=True)
        fig, axes = dark_fig(w=6, h=5)
        ax = axes[0]
        fpr_rf, tpr_rf, _ = roc_curve(y_test, proba_rf)
        auc_rf = roc_auc_score(y_test, proba_rf)
        ax.plot(fpr_rf, tpr_rf, color='#4f6ef7', lw=2.5, label=f'RF (AUC={auc_rf:.4f})')
        ax.fill_between(fpr_rf, tpr_rf, alpha=0.1, color='#4f6ef7')
        if proba_xgb is not None:
            fpr_xgb, tpr_xgb, _ = roc_curve(y_test, proba_xgb)
            auc_xgb = roc_auc_score(y_test, proba_xgb)
            ax.plot(fpr_xgb, tpr_xgb, color='#f97316', lw=2.5, label=f'XGB (AUC={auc_xgb:.4f})')
            ax.fill_between(fpr_xgb, tpr_xgb, alpha=0.1, color='#f97316')
        ax.plot([0,1],[0,1], color=MUTED, linestyle='--', lw=1.5, label='Baseline')
        ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
        ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve', fontweight='bold')
        ax.grid(True, alpha=0.15, color=BORDER)
        leg = ax.legend(loc='lower right', fontsize=9)
        for t in leg.get_texts(): t.set_color(TEXT)
        leg.get_frame().set_facecolor(BG2); leg.get_frame().set_edgecolor(BORDER)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Tabel Perbandingan Metrik</p>", unsafe_allow_html=True)
    rows = [{'Model':'Random Forest',
             'Accuracy': round(accuracy_score(y_test,pred_rf),4),
             'Precision': round(precision_score(y_test,pred_rf,zero_division=0),4),
             'Recall': round(recall_score(y_test,pred_rf,zero_division=0),4),
             'F1-Score': round(f1_score(y_test,pred_rf,zero_division=0),4),
             'ROC-AUC': round(roc_auc_score(y_test,proba_rf),4)}]
    if pred_xgb is not None:
        rows.append({'Model':'XGBoost',
                     'Accuracy': round(accuracy_score(y_test,pred_xgb),4),
                     'Precision': round(precision_score(y_test,pred_xgb,zero_division=0),4),
                     'Recall': round(recall_score(y_test,pred_xgb,zero_division=0),4),
                     'F1-Score': round(f1_score(y_test,pred_xgb,zero_division=0),4),
                     'ROC-AUC': round(roc_auc_score(y_test,proba_xgb),4)})
    st.dataframe(pd.DataFrame(rows).set_index('Model'), use_container_width=True)

    st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Efek SMOTE pada Distribusi Training</p>", unsafe_allow_html=True)
    fig, axes = dark_fig(w=10, h=4, ncols=2)
    for ax, (title, ys) in zip(axes,[
        ('Sebelum SMOTE', y_train),
        ('Setelah SMOTE', y_tr_sm)]):
        vc = pd.Series(ys).value_counts().sort_index()
        bars = ax.bar(['Tidak Dep','Depresi'], vc.values,
                       color=['#4f6ef7','#ef4444'], edgecolor=BG, width=0.45, linewidth=2)
        ax.set_title(title, fontweight='bold')
        ax.set_ylabel('Jumlah')
        ax.grid(axis='y', alpha=0.15, color=BORDER)
        for bar, val in zip(bars, vc.values):
            ax.text(bar.get_x()+bar.get_width()/2, val+8, str(val),
                     ha='center', fontweight='bold', color=TEXT, fontsize=10)
    fig.suptitle('Distribusi Kelas: Sebelum vs Sesudah SMOTE', fontweight='bold', color=TEXT)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

# ══ TAB 2
with tab2:
    K = km.n_clusters
    cluster_counts = md_full['cluster'].value_counts().sort_index()
    depr_rate = md_full.groupby('cluster')['depression_label'].agg(['mean','sum','count'])
    depr_rate.columns = ['Rasio','Jml Depresi','Total']
    depr_rate['%'] = (depr_rate['Rasio']*100).round(2)

    c_a, c_b = st.columns(2, gap="large")
    with c_a:
        st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Distribusi Data per Cluster</p>", unsafe_allow_html=True)
        fig, axes = dark_fig(w=7, h=4)
        cmap_cl = plt.cm.tab10(np.linspace(0,0.9,K))
        bars = axes[0].bar([f'C{i}' for i in range(K)], cluster_counts.values,
                            color=cmap_cl, edgecolor=BG, linewidth=1.5)
        axes[0].set_title('Jumlah Data per Cluster', fontweight='bold')
        axes[0].set_ylabel('Jumlah')
        axes[0].grid(axis='y', alpha=0.15, color=BORDER)
        for bar, val in zip(bars, cluster_counts.values):
            axes[0].text(bar.get_x()+bar.get_width()/2, val+1, str(val),
                          ha='center', fontsize=8, fontweight='bold', color=TEXT)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with c_b:
        st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>% Depresi per Cluster</p>", unsafe_allow_html=True)
        fig, axes = dark_fig(w=7, h=4)
        bar_clrs = [DANGER if v==depr_rate['%'].max() else '#4f6ef7' for v in depr_rate['%']]
        bars = axes[0].bar([f'C{i}' for i in range(K)], depr_rate['%'],
                            color=bar_clrs, edgecolor=BG, linewidth=1.5)
        axes[0].set_title('% Remaja Depresi per Cluster', fontweight='bold')
        axes[0].set_ylabel('Persentase (%)')
        axes[0].grid(axis='y', alpha=0.15, color=BORDER)
        for bar, val in zip(bars, depr_rate['%']):
            axes[0].text(bar.get_x()+bar.get_width()/2, val+0.1, f'{val}%',
                          ha='center', fontsize=8, fontweight='bold', color=TEXT)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Heatmap Profil Cluster</p>", unsafe_allow_html=True)
    prof = md_full.groupby('cluster')[CLUSTER_FEATS].mean()
    prof_norm = (prof-prof.min())/(prof.max()-prof.min())
    fig, axes = dark_fig(w=14, h=5)
    sns.heatmap(prof_norm.T, annot=prof.T, fmt='.2f', cmap='RdYlGn_r',
                linewidths=0.5, linecolor=BG, ax=axes[0],
                annot_kws={'size':8,'color':'white'},
                xticklabels=[f'Cluster {i}' for i in range(K)])
    axes[0].set_title('Profil Rata-rata Tiap Cluster (nilai ternormalisasi)', fontweight='bold')
    axes[0].tick_params(colors=MUTED, labelsize=8)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Visualisasi Cluster (PCA 2D)</p>", unsafe_allow_html=True)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_cl_all)
    fig, axes = dark_fig(w=11, h=6)
    ax = axes[0]
    cmap_pca = plt.cm.tab10(np.linspace(0,0.9,K))
    for i in range(K):
        mask = md_full['cluster'].values == i
        ax.scatter(X_pca[mask,0], X_pca[mask,1], c=[cmap_pca[i]],
                    label=f'Cluster {i}', alpha=0.6, s=40, edgecolors='none')
    dep_m = md_full['depression_label'].values == 1
    ax.scatter(X_pca[dep_m,0], X_pca[dep_m,1], c='white', marker='*', s=150,
                label='Depresi (★)', zorder=5)
    centers_pca = pca.transform(km.cluster_centers_)
    ax.scatter(centers_pca[:,0], centers_pca[:,1], c='yellow', marker='D',
                s=120, zorder=10, label='Centroid')
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)')
    ax.set_title('K-Means Cluster (PCA 2D)', fontweight='bold')
    ax.grid(True, alpha=0.1, color=BORDER)
    leg = ax.legend(fontsize=8, bbox_to_anchor=(1.01,1), loc='upper left')
    for t in leg.get_texts(): t.set_color(TEXT)
    leg.get_frame().set_facecolor(BG2); leg.get_frame().set_edgecolor(BORDER)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Tabel Profil & Tingkat Depresi per Cluster</p>", unsafe_allow_html=True)
    st.dataframe(pd.concat([prof.round(2), depr_rate['%'].rename('Depresi %')], axis=1),
                  use_container_width=True)

# ══ TAB 3
with tab3:
    n = 2 if xgb else 1
    fig, axes = dark_fig(w=14 if n==2 else 8, h=6, ncols=n)
    for ax, (name, model, clr_hi, clr_lo) in zip(axes,[
        ('Random Forest', rf, DANGER, '#4f6ef7'),
        ('XGBoost', xgb, DANGER, '#f97316')][:n]):
        fi = pd.Series(model.feature_importances_, index=feat_cols).sort_values(ascending=True)
        colors = [clr_hi if v==fi.max() else clr_lo for v in fi]
        bars = ax.barh(fi.index, fi.values, color=colors, edgecolor=BG, alpha=0.9)
        ax.set_title(f'Feature Importance — {name}', fontweight='bold')
        ax.set_xlabel('Importance Score')
        ax.grid(axis='x', alpha=0.15, color=BORDER)
        for bar, val in zip(bars, fi.values):
            ax.text(val+0.001, bar.get_y()+bar.get_height()/2,
                     f'{val:.4f}', va='center', fontsize=8, color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=9)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Tabel Feature Importance</p>", unsafe_allow_html=True)
    fi_rf  = pd.Series(rf.feature_importances_, index=feat_cols).round(4)
    fi_tbl = pd.DataFrame({'Feature':feat_cols, 'Random Forest':fi_rf.values})
    if xgb:
        fi_tbl['XGBoost'] = pd.Series(xgb.feature_importances_, index=feat_cols).round(4).values
    st.dataframe(fi_tbl.sort_values('Random Forest', ascending=False).reset_index(drop=True),
                  use_container_width=True)

# ══ TAB 4
with tab4:
    st.markdown(f"""
<div style="background:{BG2}; border:1px solid {BORDER}; border-radius:10px;
            padding:1.1rem 1.25rem; margin-bottom:1rem;">
    <p style="color:{TEXT}; font-weight:600; margin-bottom:0.4rem;">💡 Explainable AI — SHAP</p>
    <p style="color:{MUTED}; font-size:0.88rem; margin:0; line-height:1.7;">
        SHAP menjelaskan kontribusi tiap fitur terhadap prediksi model.
        Nilai SHAP positif → mendorong ke kelas <b style="color:{DANGER};">Depresi</b>,
        negatif → ke <b style="color:{SUCCESS};">Tidak Depresi</b>.
    </p>
</div>
""", unsafe_allow_html=True)

    try:
        import shap; shap_ok = True
    except: shap_ok = False

    if not shap_ok:
        st.warning("SHAP tidak terinstall. Jalankan: `pip install shap`")
    else:
        if st.button("🔄  Hitung SHAP Values"):
            with st.spinner("Menghitung SHAP values..."):
                sample = pd.DataFrame(X_tr_sm, columns=feat_cols).sample(300, random_state=42)
                exp    = shap.TreeExplainer(rf)
                sv     = exp.shap_values(sample)
                sv     = sv[1] if isinstance(sv,list) else (sv[:,:,1] if sv.ndim==3 else sv)

            col_s1, col_s2 = st.columns(2, gap="large")
            with col_s1:
                st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Summary Plot (Beeswarm)</p>", unsafe_allow_html=True)
                fig = plt.figure(figsize=(7,5), facecolor=BG)
                plt.gca().set_facecolor(BG2)
                shap.summary_plot(sv, sample, plot_type='beeswarm', show=False)
                plt.gcf().set_facecolor(BG)
                plt.gca().tick_params(colors=MUTED)
                for sp in plt.gca().spines.values(): sp.set_edgecolor(BORDER)
                plt.tight_layout(); st.pyplot(fig); plt.close()

            with col_s2:
                st.markdown(f"<p style='color:{TEXT}; font-weight:600;'>Bar Plot (Mean |SHAP|)</p>", unsafe_allow_html=True)
                fig = plt.figure(figsize=(7,5), facecolor=BG)
                plt.gca().set_facecolor(BG2)
                shap.summary_plot(sv, sample, plot_type='bar', show=False)
                plt.gcf().set_facecolor(BG)
                plt.gca().tick_params(colors=MUTED)
                for sp in plt.gca().spines.values(): sp.set_edgecolor(BORDER)
                plt.tight_layout(); st.pyplot(fig); plt.close()
        else:
            st.info("Klik tombol di atas untuk menghitung SHAP values (~10 detik).")
