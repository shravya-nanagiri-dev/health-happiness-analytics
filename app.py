"""
Predictive Quantification of Health and Happiness
Streamlit Web UI — run with: streamlit run app.py
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                              accuracy_score, f1_score, classification_report, confusion_matrix)
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import Lasso
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN

try:
    from statsmodels.tsa.arima.model import ARIMA
    HAS_ARIMA = True
except Exception:
    HAS_ARIMA = False

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense
    HAS_TF = True
except Exception:
    HAS_TF = False


# ─── PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Health & Happiness Predictor",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CUSTOM CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    h1 { color: #1F4E79; font-family: 'Georgia', serif; }
    h2 { color: #2E75B6; }
    h3 { color: #2C3E50; }
    .metric-card {
        background: white;
        border-left: 4px solid #2E75B6;
        padding: 1rem 1.2rem;
        border-radius: 6px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.08);
        margin-bottom: 0.5rem;
    }
    .stAlert { border-radius: 6px; }
    .sidebar .sidebar-content { background-color: #1F4E79; }
</style>
""", unsafe_allow_html=True)


# ─── SIDEBAR ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3209/3209265.png", width=70)
    st.title("🌍 H&H Predictor")
    st.markdown("**Predictive Quantification of Health & Happiness**")
    st.divider()

    st.subheader("📂 Upload Dataset")
    uploaded = st.file_uploader("Upload world_happiness_data.csv", type=["csv"])

    st.divider()
    st.subheader("⚙️ Settings")
    n_rf_estimators = st.slider("Random Forest Trees", 100, 500, 300, 50)
    n_clusters      = st.slider("KMeans Clusters (k)", 2, 6, 3)
    drop_life_sat   = st.checkbox("Drop Life_Satisfaction from classifier features", value=False)
    run_lstm        = st.checkbox("Run LSTM Forecast (slow)", value=False)
    st.divider()
    st.caption("B.Tech AI&DS — Health & Happiness Project")


# ─── HELPERS ────────────────────────────────────────────────────────────────
def minmax_norm(series):
    mn, mx = series.min(), series.max()
    if mx - mn == 0:
        return series * 0
    return (series - mn) / (mx - mn)

def cap_outliers_iqr(s, k=1.5):
    s = s.copy()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if pd.isna(iqr) or iqr == 0:
        return s
    return s.clip(q1 - k * iqr, q3 + k * iqr)

def reg_metrics(y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    return mae, rmse, r2

def make_sequences(arr, window):
    Xs, ys = [], []
    for i in range(window, len(arr)):
        Xs.append(arr[i-window:i])
        ys.append(arr[i])
    return np.array(Xs), np.array(ys)


# ─── MAIN ───────────────────────────────────────────────────────────────────
st.title("🌍 Predictive Quantification of Health & Happiness")
st.markdown("An end-to-end Machine Learning dashboard — preprocessing, EDA, regression, "
            "classification, clustering and forecasting on global well-being data.")

DEFAULT_CSV = Path(__file__).resolve().parent / "world_happiness_data.csv"
if uploaded is None and DEFAULT_CSV.is_file():
    uploaded = DEFAULT_CSV
elif uploaded is None:
    st.info("👈 Upload **world_happiness_data.csv** in the sidebar to begin.")
    st.stop()


# ════════════════════════════════════════════════════════════════════════════
# SECTION 1 — LOAD & PREPROCESS
# ════════════════════════════════════════════════════════════════════════════
with st.spinner("Loading and preprocessing data…"):

    df = pd.read_csv(uploaded)

    # 1. Year → int
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    id_cols    = ["Country", "Year"]
    for col in df.columns:
        if col in id_cols: continue
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Country"] = df["Country"].astype(str)
    df = df[df["Country"].str.strip().ne("")].copy()
    df = df.sort_values(["Country", "Year"]).reset_index(drop=True)

    # Dedup
    dup = df.duplicated(subset=["Country","Year"]).sum()
    if dup > 0:
        num_cols = [c for c in df.columns if c not in ["Country","Year"]]
        df = df.groupby(["Country","Year"], as_index=False)[num_cols].mean()

    # Fill missing
    num_cols = [c for c in df.columns if c not in ["Country","Year"]]
    df[num_cols] = df.groupby("Country")[num_cols].ffill()
    df[num_cols] = df.groupby("Country")[num_cols].bfill()
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    df = df[df["Year"].notna()].copy()
    df["Year"] = df["Year"].astype(int)

    # Outlier capping
    for c in [col for col in ["GDP_per_Capita","Crime_Rate","Population","Unemployment_Rate","Income_Inequality"] if col in df.columns]:
        df[c] = cap_outliers_iqr(df[c], k=1.5)
    for c in num_cols:
        df[c] = cap_outliers_iqr(df[c], k=2.0)

    # ── Feature Engineering ──────────────────────────────────────────────
    eps = 1e-9
    cols_hwc = [c for c in ["GDP_per_Capita","Healthy_Life_Expectancy","Public_Health_Expenditure"] if c in df.columns]
    if len(cols_hwc) >= 2:
        df["Health_Wealth_Composite"] = sum(minmax_norm(df[c]) for c in cols_hwc) / len(cols_hwc)

    gov_parts = []
    if "Political_Stability"  in df.columns: gov_parts.append(minmax_norm(df["Political_Stability"]))
    if "Public_Trust"         in df.columns: gov_parts.append(minmax_norm(df["Public_Trust"]))
    if "Corruption_Perception" in df.columns: gov_parts.append(1 - minmax_norm(df["Corruption_Perception"]))
    df["Governance_Score"] = np.mean(np.vstack(gov_parts), axis=0) if gov_parts else 0

    safety_parts = []
    if "Crime_Rate"          in df.columns: safety_parts.append(1 - minmax_norm(df["Crime_Rate"]))
    if "Political_Stability" in df.columns: safety_parts.append(minmax_norm(df["Political_Stability"]))
    df["Safety_Score"] = np.mean(np.vstack(safety_parts), axis=0) if safety_parts else 0

    if "GDP_per_Capita" in df.columns and "Income_Inequality" in df.columns:
        df["Affordability_Equality_Proxy"] = df["GDP_per_Capita"] / (df["Income_Inequality"] + eps)
    if "Urbanization_Rate" in df.columns and "Internet_Access" in df.columns:
        df["Urban_Digital_Advantage"] = df["Urbanization_Rate"] * df["Internet_Access"]

    for base_col in ["Happiness_Score","GDP_per_Capita"]:
        if base_col in df.columns:
            df[f"{base_col}_YoY_Change"]  = df.groupby("Country")[base_col].diff()
            df[f"{base_col}_RollMean_3"]  = df.groupby("Country")[base_col].rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
            df[f"{base_col}_RollMean_5"]  = df.groupby("Country")[base_col].rolling(5, min_periods=1).mean().reset_index(level=0, drop=True)

    eng_cols = [c for c in df.columns if c not in ["Country","Year"]]
    df[eng_cols] = df[eng_cols].fillna(0)

    if "Happiness_Score" in df.columns:
        q1 = df["Happiness_Score"].quantile(0.25)
        q3 = df["Happiness_Score"].quantile(0.75)
        df["Happiness_Tier"] = df["Happiness_Score"].apply(lambda x: "Low" if x<=q1 else ("High" if x>=q3 else "Medium"))

    # Country encoding
    cc = df["Country"].value_counts()
    df["Country_FreqEnc"] = df["Country"].map(cc).astype(float)
    use_ohe = df["Country"].nunique() <= 30
    if use_ohe:
        ohe = pd.get_dummies(df["Country"], prefix="CTRY", drop_first=True)
        df_model = pd.concat([df.drop(columns=["Country"]), ohe], axis=1)
    else:
        df_model = df.drop(columns=["Country"]).copy()

    latest_year = int(df["Year"].max())
    latest      = df[df["Year"] == latest_year].copy()


# ── Summary row ──────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("🌐 Countries",    df["Country"].nunique())
col2.metric("📅 Years",        f"{int(df['Year'].min())} – {int(df['Year'].max())}")
col3.metric("📊 Total Rows",   f"{len(df):,}")
col4.metric("🔢 Features",     len(df.columns) - 2)

st.divider()


# ════════════════════════════════════════════════════════════════════════════
# TABS
# ════════════════════════════════════════════════════════════════════════════
tab_eda, tab_regression, tab_classification, tab_clustering, tab_forecast = st.tabs([
    "📊 EDA",
    "📈 Regression",
    "🏷️ Classification",
    "🔵 Clustering",
    "🔮 Forecasting"
])


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — EDA
# ════════════════════════════════════════════════════════════════════════════
with tab_eda:
    st.header("Exploratory Data Analysis")

    # Country profiles table
    st.subheader(f"🏆 Country Profiles — Latest Year ({latest_year})")
    profile_cols = ["Country","Year"] + [c for c in ["Happiness_Score","Life_Satisfaction",
                   "Health_Wealth_Composite","Governance_Score","Safety_Score"] if c in latest.columns]
    profiles_df = latest[profile_cols].sort_values(profile_cols[2] if len(profile_cols)>2 else "Country",
                                                    ascending=False).reset_index(drop=True)
    st.dataframe(profiles_df, use_container_width=True, height=280)

    col_dl = st.columns(1)[0]
    col_dl.download_button("⬇️ Download Country Profiles CSV",
                           profiles_df.to_csv(index=False), "country_profiles_latest_year.csv")

    st.divider()

    # Top / Bottom 10
    if "Happiness_Score" in latest.columns:
        c_top, c_bot = st.columns(2)
        top10 = latest.sort_values("Happiness_Score", ascending=False).head(10)[["Country","Happiness_Score"]].reset_index(drop=True)
        bot10 = latest.sort_values("Happiness_Score").head(10)[["Country","Happiness_Score"]].reset_index(drop=True)
        with c_top:
            st.subheader("🥇 Top 10 Happiest")
            st.dataframe(top10, use_container_width=True)
        with c_bot:
            st.subheader("⚠️ Bottom 10")
            st.dataframe(bot10, use_container_width=True)

    st.divider()

    # Distribution plots
    st.subheader("📉 Feature Distributions")
    key_cols = [c for c in ["Happiness_Score","Life_Satisfaction","GDP_per_Capita",
                             "Healthy_Life_Expectancy","Crime_Rate","Income_Inequality"] if c in df.columns]
    dist_choice = st.multiselect("Choose columns to plot", key_cols, default=key_cols[:4])

    if dist_choice:
        ncols = 2
        nrows = -(-len(dist_choice)//ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.5*nrows))
        axes = axes.flatten() if hasattr(axes, "flatten") else [axes]
        for i, c in enumerate(dist_choice):
            axes[i].hist(df[c].dropna(), bins=30, color="#2E75B6", edgecolor="white", alpha=0.85)
            axes[i].set_title(c, fontsize=11, fontweight="bold")
            axes[i].set_xlabel(c, fontsize=9)
            axes[i].set_ylabel("Count", fontsize=9)
        for j in range(i+1, len(axes)):
            axes[j].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    # Correlation heatmap
    st.subheader("🔥 Correlation Heatmap")
    num_only = df.drop(columns=["Country","Happiness_Tier"], errors="ignore").select_dtypes(include=[np.number])
    top_num  = list(num_only.var().sort_values(ascending=False).head(15).index)
    corr     = num_only[top_num].corr()

    fig2, ax2 = plt.subplots(figsize=(11, 8))
    im = ax2.imshow(corr.values, aspect="auto", cmap="RdYlBu_r")
    ax2.set_xticks(range(len(top_num))); ax2.set_xticklabels(top_num, rotation=90, fontsize=8)
    ax2.set_yticks(range(len(top_num))); ax2.set_yticklabels(top_num, fontsize=8)
    ax2.set_title("Correlation Heatmap (Top 15 Features)", fontsize=12, fontweight="bold")
    fig2.colorbar(im, ax=ax2)
    fig2.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

    st.divider()

    # Scatter plots
    st.subheader("🔵 Happiness vs Drivers")
    if "Happiness_Score" in df.columns:
        drivers = [c for c in ["GDP_per_Capita","Healthy_Life_Expectancy","Public_Trust",
                               "Crime_Rate","Income_Inequality","Governance_Score",
                               "Health_Wealth_Composite"] if c in df.columns]
        driver_pick = st.selectbox("Select driver to plot against Happiness_Score", drivers)
        fig3, ax3 = plt.subplots(figsize=(8, 4))
        ax3.scatter(df[driver_pick], df["Happiness_Score"], alpha=0.4, color="#1F4E79", s=18)
        ax3.set_xlabel(driver_pick, fontsize=10); ax3.set_ylabel("Happiness_Score", fontsize=10)
        ax3.set_title(f"Happiness_Score vs {driver_pick}", fontsize=11, fontweight="bold")
        fig3.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)

    st.divider()

    # Trend lines
    st.subheader("📈 Happiness Trend by Country")
    if "Happiness_Score" in df.columns:
        all_countries = sorted(df["Country"].unique())
        sel_countries = st.multiselect("Select countries", all_countries, default=all_countries[:5])
        if sel_countries:
            fig4, ax4 = plt.subplots(figsize=(10, 4))
            for c in sel_countries:
                sub = df[df["Country"]==c].sort_values("Year")
                ax4.plot(sub["Year"], sub["Happiness_Score"], marker="o", markersize=4, label=c)
            ax4.set_xlabel("Year"); ax4.set_ylabel("Happiness_Score")
            ax4.set_title("Happiness_Score Trends", fontsize=11, fontweight="bold")
            ax4.legend(fontsize=8, ncol=3)
            fig4.tight_layout()
            st.pyplot(fig4)
            plt.close(fig4)


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — REGRESSION
# ════════════════════════════════════════════════════════════════════════════
with tab_regression:
    st.header("Regression — Predict Happiness Score")
    st.markdown("Trains **Lasso Regression** and **Random Forest** on a time-aware split, "
                "then compares RMSE / MAE / R².")

    if "Happiness_Score" not in df_model.columns:
        st.error("Happiness_Score column not found in dataset.")
    else:
        if st.button("▶️ Run Regression Models", type="primary"):
            with st.spinner("Training models…"):
                TARGET = "Happiness_Score"
                y  = pd.to_numeric(df_model[TARGET], errors="coerce")
                X  = df_model.drop(columns=[TARGET, "Happiness_Tier"], errors="ignore").copy()
                mask = y.notna() & np.isfinite(y)
                X, y = X.loc[mask].copy(), y.loc[mask].copy()

                years      = df.loc[mask, "Year"].astype(int)
                split_year = int(np.quantile(years.unique(), 0.8))
                train_idx  = years <= split_year
                test_idx   = years >  split_year

                X_train, y_train = X.loc[train_idx], y.loc[train_idx]
                X_test,  y_test  = X.loc[test_idx],  y.loc[test_idx]

                scaler   = StandardScaler()
                Xtr_sc   = scaler.fit_transform(X_train)
                Xte_sc   = scaler.transform(X_test)

                lasso = Lasso(alpha=0.001, max_iter=10000, random_state=42)
                lasso.fit(Xtr_sc, y_train)
                pred_lasso = lasso.predict(Xte_sc)

                rf = RandomForestRegressor(n_estimators=n_rf_estimators, random_state=42, n_jobs=-1)
                rf.fit(X_train, y_train)
                pred_rf = rf.predict(X_test)

            mae_l, rmse_l, r2_l = reg_metrics(y_test, pred_lasso)
            mae_r, rmse_r, r2_r = reg_metrics(y_test, pred_rf)

            # Metric cards
            st.subheader("📊 Model Comparison")
            c1, c2, c3 = st.columns(3)
            c1.metric("Lasso RMSE",    f"{rmse_l:.4f}", delta=f"{rmse_l-rmse_r:+.4f} vs RF")
            c2.metric("Lasso MAE",     f"{mae_l:.4f}")
            c3.metric("Lasso R²",      f"{r2_l:.4f}")
            c1, c2, c3 = st.columns(3)
            c1.metric("Random Forest RMSE", f"{rmse_r:.4f}")
            c2.metric("Random Forest MAE",  f"{mae_r:.4f}")
            c3.metric("Random Forest R²",   f"{r2_r:.4f}")

            cmp_df = pd.DataFrame([
                {"Model":"Lasso (scaled)",  "MAE":mae_l, "RMSE":rmse_l, "R2":r2_l},
                {"Model":"RandomForest",    "MAE":mae_r, "RMSE":rmse_r, "R2":r2_r},
            ]).sort_values("RMSE").reset_index(drop=True)
            st.dataframe(cmp_df, use_container_width=True)
            st.download_button("⬇️ Download Model Comparison CSV",
                               cmp_df.to_csv(index=False), "model_comparison_regression.csv")

            st.divider()

            # Actual vs Predicted plot
            st.subheader("📉 Actual vs Predicted (first 200 test rows)")
            fig5, ax5 = plt.subplots(figsize=(11, 4))
            n_show = min(200, len(y_test))
            ax5.plot(range(n_show), y_test.values[:n_show],  label="Actual",    color="#1F4E79", linewidth=1.5)
            ax5.plot(range(n_show), pred_rf[:n_show],         label="RF Pred",   color="#2E75B6", linestyle="--")
            ax5.plot(range(n_show), pred_lasso[:n_show],      label="Lasso Pred",color="#E74C3C", linestyle=":")
            ax5.legend(); ax5.set_title("Actual vs Predicted", fontsize=11, fontweight="bold")
            ax5.set_xlabel("Test Row Index"); ax5.set_ylabel("Happiness Score")
            fig5.tight_layout()
            st.pyplot(fig5)
            plt.close(fig5)

            st.divider()

            # Feature importance
            st.subheader("🔍 Random Forest Feature Importance (Top 15)")
            imp = pd.Series(rf.feature_importances_, index=X_train.columns)\
                    .sort_values(ascending=False).head(15)
            fig6, ax6 = plt.subplots(figsize=(10, 4))
            ax6.bar(imp.index, imp.values, color="#2E75B6", edgecolor="white")
            ax6.set_xticklabels(imp.index, rotation=90, fontsize=8)
            ax6.set_title("Feature Importance", fontsize=11, fontweight="bold")
            fig6.tight_layout()
            st.pyplot(fig6)
            plt.close(fig6)

            # Download predictions
            pred_out = X_test.copy()
            pred_out["y_true"]     = y_test.values
            pred_out["pred_lasso"] = pred_lasso
            pred_out["pred_rf"]    = pred_rf
            pred_out["Year"]       = years.loc[test_idx].values
            st.download_button("⬇️ Download Test Predictions CSV",
                               pred_out.to_csv(index=False), "predictions_test_regression.csv")


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — CLASSIFICATION
# ════════════════════════════════════════════════════════════════════════════
with tab_classification:
    st.header("Classification — Predict Happiness Tier")
    st.markdown("Classifies each country-year into **High / Medium / Low** happiness tier "
                "using a Random Forest Classifier.")

    if "Happiness_Tier" not in df_model.columns:
        st.error("Happiness_Tier not available.")
    else:
        if st.button("▶️ Run Classifier", type="primary"):
            with st.spinner("Training classifier…"):
                clf_df = df_model.copy()
                drop_c = ["Happiness_Tier"]
                if "Happiness_Score" in clf_df.columns: drop_c.append("Happiness_Score")
                if drop_life_sat and "Life_Satisfaction" in clf_df.columns: drop_c.append("Life_Satisfaction")

                Xc = clf_df.drop(columns=drop_c, errors="ignore").copy()
                yc = clf_df["Happiness_Tier"].astype(str).copy()

                years_c    = df["Year"].astype(int)
                split_year = int(np.quantile(years_c.unique(), 0.8))
                tr_idx, te_idx = years_c <= split_year, years_c > split_year

                Xc_train, yc_train = Xc.loc[tr_idx], yc.loc[tr_idx]
                Xc_test,  yc_test  = Xc.loc[te_idx], yc.loc[te_idx]

                clf_model = RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=-1)
                clf_model.fit(Xc_train, yc_train)
                pred_tier = clf_model.predict(Xc_test)

            acc = accuracy_score(yc_test, pred_tier)
            f1m = f1_score(yc_test, pred_tier, average="macro")

            c1, c2 = st.columns(2)
            c1.metric("🎯 Accuracy",  f"{acc:.4f}")
            c2.metric("📐 Macro F1", f"{f1m:.4f}")

            st.subheader("📋 Classification Report")
            report = classification_report(yc_test, pred_tier, output_dict=True)
            st.dataframe(pd.DataFrame(report).T.round(4), use_container_width=True)

            st.subheader("🗂️ Confusion Matrix")
            labels = ["Low","Medium","High"]
            cm = confusion_matrix(yc_test, pred_tier, labels=labels)
            fig7, ax7 = plt.subplots(figsize=(5, 4))
            im = ax7.imshow(cm, cmap="Blues")
            ax7.set_xticks(range(3)); ax7.set_xticklabels(labels)
            ax7.set_yticks(range(3)); ax7.set_yticklabels(labels)
            ax7.set_xlabel("Predicted"); ax7.set_ylabel("Actual")
            ax7.set_title("Confusion Matrix", fontweight="bold")
            for i in range(3):
                for j in range(3):
                    ax7.text(j, i, cm[i,j], ha="center", va="center",
                             color="white" if cm[i,j] > cm.max()/2 else "black", fontsize=14)
            fig7.colorbar(im, ax=ax7)
            fig7.tight_layout()
            st.pyplot(fig7)
            plt.close(fig7)

            tier_out = pd.DataFrame({"Year": years_c.loc[te_idx].values,
                                     "y_true": yc_test.values, "y_pred": pred_tier})
            st.download_button("⬇️ Download Tier Predictions CSV",
                               tier_out.to_csv(index=False), "tier_predictions_test.csv")


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — CLUSTERING
# ════════════════════════════════════════════════════════════════════════════
with tab_clustering:
    st.header("Clustering — Country Well-Being Segments")
    st.markdown(f"Groups countries into **{n_clusters} KMeans clusters** and **DBSCAN** segments "
                f"based on latest-year ({latest_year}) profiles.")

    cluster_features = [c for c in [
        "Happiness_Score","Life_Satisfaction","Health_Wealth_Composite",
        "Governance_Score","Safety_Score","GDP_per_Capita","Healthy_Life_Expectancy",
        "Public_Trust","Crime_Rate","Income_Inequality",
        "Internet_Access","Education_Index","Work_Life_Balance"
    ] if c in latest.columns]

    if len(cluster_features) < 3:
        st.error("Not enough features for clustering in dataset.")
    else:
        if st.button("▶️ Run Clustering", type="primary"):
            with st.spinner("Running KMeans + DBSCAN…"):
                Xcl = latest[cluster_features].copy()
                Xcl = Xcl.replace([np.inf,-np.inf], np.nan).fillna(Xcl.median(numeric_only=True))
                scaler_cl = StandardScaler()
                Xcl_sc    = scaler_cl.fit_transform(Xcl)

                cl_df = latest.copy()
                cl_df["Cluster_KMeans"] = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)\
                                            .fit_predict(Xcl_sc)
                cl_df["Cluster_DBSCAN"] = DBSCAN(eps=0.8, min_samples=5).fit_predict(Xcl_sc)

                pca  = PCA(n_components=2, random_state=42)
                X2   = pca.fit_transform(Xcl_sc)

            # PCA scatter
            st.subheader("🔵 KMeans Clusters (PCA 2D)")
            fig8, ax8 = plt.subplots(figsize=(8, 5))
            colors = ["#2E75B6","#E74C3C","#27AE60","#F39C12","#8E44AD","#1ABC9C"]
            for k in sorted(cl_df["Cluster_KMeans"].unique()):
                mask = cl_df["Cluster_KMeans"].values == k
                ax8.scatter(X2[mask, 0], X2[mask, 1],
                            label=f"Cluster {k}", color=colors[k % len(colors)], alpha=0.8, s=60)
            ax8.set_xlabel("PC1"); ax8.set_ylabel("PC2")
            ax8.set_title(f"KMeans (k={n_clusters}) — Latest Year", fontweight="bold")
            ax8.legend()
            fig8.tight_layout()
            st.pyplot(fig8)
            plt.close(fig8)

            st.divider()

            # Cluster profiles
            st.subheader("📊 KMeans Cluster Profiles (Mean Values)")
            profile = cl_df.groupby("Cluster_KMeans")[cluster_features].mean(numeric_only=True)\
                           .round(3).reset_index()
            st.dataframe(profile, use_container_width=True)
            st.download_button("⬇️ Download Cluster Profiles CSV",
                               profile.to_csv(index=False), "cluster_profiles_kmeans.csv")

            st.divider()

            # Country list per cluster
            st.subheader("🌍 Countries per Cluster")
            for k in sorted(cl_df["Cluster_KMeans"].unique()):
                with st.expander(f"Cluster {k}"):
                    sub = cl_df[cl_df["Cluster_KMeans"]==k]\
                              .sort_values("Happiness_Score", ascending=False)\
                              [["Country","Happiness_Score","Life_Satisfaction","Health_Wealth_Composite"]]\
                              .reset_index(drop=True)
                    st.dataframe(sub, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 5 — FORECASTING
# ════════════════════════════════════════════════════════════════════════════
with tab_forecast:
    st.header("Forecasting — ARIMA + LSTM")
    st.markdown("Time-series forecasting of **Happiness Score** for the global average "
                "or a specific country.")

    if "Happiness_Score" not in df.columns:
        st.error("Happiness_Score not available for forecasting.")
    else:
        mode   = st.radio("Forecast mode", ["Global Average","Specific Country"])
        if mode == "Specific Country":
            sel_c = st.selectbox("Select country", sorted(df["Country"].unique()))

        if st.button("▶️ Run Forecast", type="primary"):
            with st.spinner("Running ARIMA…"):
                if mode == "Global Average":
                    series_df  = df.groupby("Year")["Happiness_Score"].mean().reset_index().sort_values("Year")
                    series_name = "Global Mean Happiness"
                else:
                    series_df  = df[df["Country"]==sel_c].sort_values("Year")[["Year","Happiness_Score"]].dropna()
                    series_name = f"{sel_c} Happiness"

            if len(series_df) < 8:
                st.warning("Need at least 8 time points for forecasting. Add more years to your dataset.")
            else:
                y_ts    = series_df["Happiness_Score"].values.astype(float)
                n       = len(y_ts)
                n_train = int(n * 0.8)
                train_ts, test_ts = y_ts[:n_train], y_ts[n_train:]

                # ── ARIMA ────────────────────────────────────────────────
                if HAS_ARIMA:
                    try:
                        with st.spinner("Fitting ARIMA…"):
                            m = ARIMA(train_ts, order=(1,1,1)).fit()
                            fc = m.forecast(steps=len(test_ts))

                        mae  = mean_absolute_error(test_ts, fc)
                        rmse = np.sqrt(mean_squared_error(test_ts, fc))

                        st.subheader(f"📈 ARIMA Forecast — {series_name}")
                        ca, cb = st.columns(2)
                        ca.metric("ARIMA MAE",  f"{mae:.4f}")
                        cb.metric("ARIMA RMSE", f"{rmse:.4f}")

                        fig9, ax9 = plt.subplots(figsize=(10, 4))
                        ax9.plot(range(n), y_ts, label="Actual", color="#1F4E79", linewidth=2)
                        ax9.plot(range(n_train, n), fc, label="ARIMA Forecast",
                                 color="#E74C3C", linestyle="--", linewidth=2)
                        ax9.axvline(n_train, color="gray", linestyle=":", alpha=0.6, label="Train/Test split")
                        ax9.set_xlabel("Time Step"); ax9.set_ylabel("Happiness Score")
                        ax9.set_title(f"ARIMA(1,1,1) — {series_name}", fontweight="bold")
                        ax9.legend()
                        fig9.tight_layout()
                        st.pyplot(fig9)
                        plt.close(fig9)
                    except Exception as e:
                        st.error(f"ARIMA failed: {e}")
                else:
                    st.warning("statsmodels not installed — ARIMA skipped.")

                # ── LSTM ─────────────────────────────────────────────────
                if run_lstm:
                    if HAS_TF:
                        try:
                            with st.spinner("Training LSTM (this takes ~30 sec)…"):
                                lookback   = 3
                                scaler_ts  = MinMaxScaler()
                                tr_sc      = scaler_ts.fit_transform(train_ts.reshape(-1,1)).flatten()
                                te_sc      = scaler_ts.transform(test_ts.reshape(-1,1)).flatten()

                                Xs, ys   = make_sequences(tr_sc, lookback)
                                combined = np.concatenate([tr_sc[-lookback:], te_sc])
                                Xte, yte = make_sequences(combined, lookback)

                                Xs  = Xs.reshape(-1, lookback, 1)
                                Xte = Xte.reshape(-1, lookback, 1)

                                lstm = Sequential([LSTM(10, activation="relu", input_shape=(lookback,1)), Dense(1)])
                                lstm.compile(optimizer="adam", loss="mse")
                                lstm.fit(Xs, ys, epochs=120, batch_size=8, verbose=0)

                                pred_sc = lstm.predict(Xte, verbose=0).flatten()
                                pred    = scaler_ts.inverse_transform(pred_sc.reshape(-1,1)).flatten()

                            mae_l  = mean_absolute_error(test_ts, pred)
                            rmse_l = np.sqrt(mean_squared_error(test_ts, pred))

                            st.subheader(f"🤖 LSTM Forecast — {series_name}")
                            cl, cr = st.columns(2)
                            cl.metric("LSTM MAE",  f"{mae_l:.4f}")
                            cr.metric("LSTM RMSE", f"{rmse_l:.4f}")

                            figL, axL = plt.subplots(figsize=(10, 4))
                            axL.plot(range(n), y_ts, label="Actual", color="#1F4E79", linewidth=2)
                            axL.plot(range(n_train, n), pred, label="LSTM Forecast",
                                     color="#27AE60", linestyle="--", linewidth=2)
                            axL.axvline(n_train, color="gray", linestyle=":", alpha=0.6)
                            axL.set_xlabel("Time Step"); axL.set_ylabel("Happiness Score")
                            axL.set_title(f"LSTM — {series_name}", fontweight="bold")
                            axL.legend()
                            figL.tight_layout()
                            st.pyplot(figL)
                            plt.close(figL)
                        except Exception as e:
                            st.error(f"LSTM failed: {e}")
                    else:
                        st.warning("TensorFlow not installed — LSTM skipped.")
                else:
                    st.info("LSTM is turned off. Enable it in the sidebar settings.")

st.divider()
st.caption("Predictive Quantification of Health & Happiness — B.Tech AI&DS Project")
