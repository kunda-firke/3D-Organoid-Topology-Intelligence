"""
CELLIX — Cell Classification Intelligence System
Predict cell type using a RandomForest Pipeline · Explainable AI · Batch Processing
"""

import streamlit as st
import numpy as np
import pandas as pd
import pickle
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import io, warnings

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="3D Organoid Topology Intelligence",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
# CUSTOM CSS — Dark premium theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0a0f1e;
    color: #e2e8f0;
}
.stApp { background-color: #0a0f1e; }

/* ── Hide streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Hero Banner ── */
.hero-banner {
    background: linear-gradient(135deg, #0d1b4b 0%, #1a3a6b 50%, #0e4b8a 100%);
    border-radius: 18px;
    padding: 36px 40px;
    margin-bottom: 28px;
    border: 1px solid rgba(100,160,255,0.15);
    box-shadow: 0 8px 40px rgba(0,80,200,0.25);
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 280px; height: 280px;
    background: radial-gradient(circle, rgba(80,150,255,0.18) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(80,150,255,0.15);
    border: 1px solid rgba(80,150,255,0.3);
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 12px;
    font-weight: 600;
    color: #7fb3ff;
    margin-bottom: 14px;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.hero-title {
    font-size: 32px;
    font-weight: 800;
    color: #ffffff;
    margin: 0 0 8px 0;
    letter-spacing: -0.5px;
}
.hero-subtitle {
    font-size: 15px;
    color: rgba(180,210,255,0.75);
    margin: 0;
    font-weight: 400;
}
.hero-emoji { font-size: 46px; margin-right: 12px; vertical-align: middle; }

/* ── Tab bar ── */
.tab-bar {
    display: flex;
    gap: 6px;
    margin-bottom: 28px;
}
.stTabs [data-baseweb="tab-list"] {
    background: #111827;
    border-radius: 12px;
    padding: 4px;
    border: 1px solid rgba(255,255,255,0.06);
    gap: 2px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 8px 20px;
    font-weight: 600;
    font-size: 14px;
    color: #94a3b8;
    background: transparent;
    border: none;
    transition: all 0.2s;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #1e40af, #1d4ed8) !important;
    color: white !important;
    box-shadow: 0 2px 12px rgba(37,99,235,0.4);
}
.stTabs [data-baseweb="tab-border"] { display: none; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 8px; }

/* ── Section header ── */
.section-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 20px;
    padding-bottom: 12px;
    border-bottom: 1px solid rgba(255,255,255,0.07);
}
.section-header-icon {
    font-size: 20px;
}
.section-header-text {
    font-size: 18px;
    font-weight: 700;
    color: #3b82f6;
    letter-spacing: -0.2px;
}

/* ── Cards ── */
.metric-card {
    background: linear-gradient(145deg, #111827, #1a2540);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 20px 22px;
    margin-bottom: 14px;
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: rgba(59,130,246,0.3); }

.result-card {
    background: linear-gradient(135deg, #0d2a4a 0%, #0a1f3d 100%);
    border: 1.5px solid rgba(59,130,246,0.4);
    border-radius: 16px;
    padding: 28px 32px;
    text-align: center;
    box-shadow: 0 4px 30px rgba(37,99,235,0.2);
}
.result-label {
    font-size: 12px;
    font-weight: 600;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 8px;
}
.result-value {
    font-size: 52px;
    font-weight: 800;
    background: linear-gradient(135deg, #60a5fa, #a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1;
    margin-bottom: 8px;
}
.result-sub {
    font-size: 13px;
    color: #94a3b8;
}

.confidence-badge {
    display: inline-block;
    padding: 6px 18px;
    border-radius: 20px;
    font-size: 13px;
    font-weight: 700;
    margin-top: 10px;
}
.conf-high { background: rgba(16,185,129,0.15); color: #34d399; border: 1px solid rgba(16,185,129,0.3); }
.conf-med  { background: rgba(245,158,11,0.15); color: #fbbf24; border: 1px solid rgba(245,158,11,0.3); }
.conf-low  { background: rgba(239,68,68,0.15);  color: #f87171; border: 1px solid rgba(239,68,68,0.3); }

/* ── Sliders ── */
.stSlider label { color: #94a3b8 !important; font-size: 13px !important; font-weight: 500 !important; }
.stSlider [data-baseweb="slider"] { margin-top: 6px; }
.stSlider [data-testid="stThumbValue"] { color: #60a5fa !important; font-weight: 700 !important; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #1d4ed8, #2563eb) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 12px 28px !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    letter-spacing: 0.02em !important;
    transition: all 0.2s !important;
    box-shadow: 0 4px 15px rgba(37,99,235,0.35) !important;
    width: 100% !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(37,99,235,0.5) !important;
}

/* ── File uploader ── */
.stFileUploader {
    background: #111827 !important;
    border: 1.5px dashed rgba(59,130,246,0.3) !important;
    border-radius: 12px !important;
}

/* ── Dataframe ── */
.stDataFrame { border-radius: 10px; overflow: hidden; }

/* ── Info / warning boxes ── */
.stAlert { border-radius: 10px !important; }

/* ── Divider ── */
hr { border-color: rgba(255,255,255,0.06) !important; }

/* ── Feature group label ── */
.feat-group {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #475569;
    margin: 18px 0 8px 0;
    padding-left: 2px;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# LOAD ARTIFACTS
# ─────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("label_encoder.pkl", "rb") as f:
        label_classes = pickle.load(f)          # numpy array of class names
    with open("feature_names.pkl", "rb") as f:
        feature_names = pickle.load(f)
    with open("feature_stats.pkl", "rb") as f:
        feature_stats = pickle.load(f)
    model = joblib.load("cell_model.pkl")
    return label_classes, feature_names, feature_stats, model

try:
    label_classes, feature_names, feature_stats, model = load_artifacts()
    ARTIFACTS_OK = True
except Exception as e:
    ARTIFACTS_OK = False
    LOAD_ERROR = str(e)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def short_name(full_name: str) -> str:
    """Strip the long prefix for display."""
    n = full_name.replace("Value of Default_", "").replace("_50.0_μm", " (50μm)")
    return n.replace("_", " ").title()

def predict_single(values: list):
    arr = np.array(values).reshape(1, -1)
    pred_idx = model.predict(arr)[0]
    probas = model.predict_proba(arr)[0]
    cell_type = label_classes[pred_idx]
    confidence = float(probas[pred_idx])
    return cell_type, confidence, probas, pred_idx

def confidence_badge_html(conf: float) -> str:
    pct = conf * 100
    if pct >= 70:
        cls, label = "conf-high", f"✓ High Confidence  {pct:.1f}%"
    elif pct >= 45:
        cls, label = "conf-med",  f"⚠ Moderate Confidence  {pct:.1f}%"
    else:
        cls, label = "conf-low",  f"✗ Low Confidence  {pct:.1f}%"
    return f'<span class="confidence-badge {cls}">{label}</span>'

def prob_bar_chart(probas, classes):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    fig.patch.set_facecolor("#111827")
    ax.set_facecolor("#111827")

    colors = ["#3b82f6" if i == np.argmax(probas) else "#1e3a5f"
              for i in range(len(classes))]
    bars = ax.barh(classes, probas * 100, color=colors,
                   height=0.55, edgecolor="none")

    for bar, val in zip(bars, probas * 100):
        ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va='center', ha='left',
                color="#94a3b8", fontsize=9, fontfamily='sans-serif')

    ax.set_xlabel("Probability (%)", color="#64748b", fontsize=10)
    ax.tick_params(colors="#94a3b8", labelsize=10)
    ax.spines[['top', 'right', 'left', 'bottom']].set_visible(False)
    ax.xaxis.set_tick_params(color="#1e293b")
    ax.set_xlim(0, 110)
    ax.grid(axis='x', color="#1e293b", linewidth=0.5)
    fig.tight_layout(pad=1.2)
    return fig

def feature_importance_chart():
    rf = model.named_steps.get("randomforestclassifier") or \
         model.named_steps.get("clf") or \
         [v for v in model.named_steps.values()
          if hasattr(v, "feature_importances_")]
    if isinstance(rf, list):
        rf = rf[0] if rf else None
    if rf is None or not hasattr(rf, "feature_importances_"):
        return None

    imps = rf.feature_importances_
    idx  = np.argsort(imps)[::-1]
    names = [short_name(feature_names[i]) for i in idx]
    vals  = imps[idx]

    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("#111827")
    ax.set_facecolor("#111827")

    cmap = plt.cm.Blues(np.linspace(0.4, 0.9, len(vals)))
    ax.barh(names[::-1], vals[::-1] * 100, color=cmap[::-1],
            height=0.6, edgecolor="none")

    ax.set_xlabel("Importance (%)", color="#64748b", fontsize=10)
    ax.tick_params(colors="#94a3b8", labelsize=9)
    ax.spines[['top', 'right', 'left', 'bottom']].set_visible(False)
    ax.grid(axis='x', color="#1e293b", linewidth=0.5)
    fig.tight_layout(pad=1.2)
    return fig


# ─────────────────────────────────────────────
# HERO BANNER
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
  <div class="hero-pill">🔬 AI-POWERED</div>
  <div>
    <span class="hero-emoji">🧬</span>
    <span class="hero-title">3D Organoid Topology Intelligence</span>
  </div>
  <p class="hero-subtitle">
    Predict cell type using RandomForest Pipeline &nbsp;·&nbsp; Explainable AI &nbsp;·&nbsp; Batch Processing
  </p>
</div>
""", unsafe_allow_html=True)

if not ARTIFACTS_OK:
    st.error(f"❌ Failed to load model artifacts. Make sure all .pkl files are in the same directory.\n\n`{LOAD_ERROR}`")
    st.stop()


# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔬 Single Cell Prediction", "📂 Batch CSV Prediction", "📊 Model Insights"])


# ════════════════════════════════════════════
# TAB 1 — SINGLE PREDICTION
# ════════════════════════════════════════════
with tab1:
    col_in, col_out = st.columns([1.15, 1], gap="large")

    with col_in:
        # ── Section: Core Spatial Features
        st.markdown("""
        <div class="section-header">
          <span class="section-header-icon">🧫</span>
          <span class="section-header-text">Core Spatial Features</span>
        </div>
        """, unsafe_allow_html=True)

        inputs = {}
        spatial_features = feature_names[:5]
        ratio_features   = feature_names[5:8]
        neighbor_features = feature_names[8:10]
        crystal_features  = feature_names[10:]

        st.markdown('<div class="feat-group">Distance & Axis Measurements</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        for i, feat in enumerate(spatial_features):
            s = feature_stats[feat]
            col = c1 if i % 2 == 0 else c2
            with col:
                inputs[feat] = st.slider(
                    short_name(feat),
                    min_value=float(s["min"]),
                    max_value=float(s["max"]),
                    value=float(s["mean"]),
                    step=round((s["max"] - s["min"]) / 200, 6),
                    key=feat,
                )

        st.markdown('<div class="feat-group">Shape Ratios</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        for i, feat in enumerate(ratio_features):
            s = feature_stats[feat]
            col = c1 if i % 2 == 0 else c2
            with col:
                inputs[feat] = st.slider(
                    short_name(feat),
                    min_value=float(s["min"]),
                    max_value=float(s["max"]),
                    value=float(s["mean"]),
                    step=round((s["max"] - s["min"]) / 200, 8),
                    key=feat,
                )

        st.markdown('<div class="feat-group">Neighbor & Crystal Metrics</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        for i, feat in enumerate(neighbor_features + crystal_features):
            s = feature_stats[feat]
            col = c1 if i % 2 == 0 else c2
            with col:
                inputs[feat] = st.slider(
                    short_name(feat),
                    min_value=float(s["min"]),
                    max_value=float(s["max"]),
                    value=float(s["mean"]),
                    step=round((s["max"] - s["min"]) / 200, 6),
                    key=feat,
                )

        st.markdown("<br>", unsafe_allow_html=True)
        run_btn = st.button("🔬 Classify Cell", use_container_width=True)

        # Store inputs in session state when button is clicked
        if run_btn:
            st.session_state["last_inputs"] = [inputs[f] for f in feature_names]
            st.session_state["classified"] = True

    # ── Right column: Result
    with col_out:
        st.markdown("""
        <div class="section-header">
          <span class="section-header-icon">🎯</span>
          <span class="section-header-text">Classification Result</span>
        </div>
        """, unsafe_allow_html=True)

        if not st.session_state.get("classified", False):
            # Placeholder before first prediction
            st.markdown("""
            <div style="
                background: linear-gradient(145deg, #111827, #1a2540);
                border: 1.5px dashed rgba(59,130,246,0.25);
                border-radius: 16px;
                padding: 60px 32px;
                text-align: center;
            ">
              <div style="font-size: 52px; margin-bottom: 16px;">🔬</div>
              <div style="color: #475569; font-size: 15px; font-weight: 500;">
                Adjust the feature sliders on the left,<br>then click <strong style="color:#3b82f6;">Classify Cell</strong> to see the prediction.
              </div>
            </div>
            """, unsafe_allow_html=True)

        else:
            values = st.session_state["last_inputs"]
            cell_type, confidence, probas, pred_idx = predict_single(values)
            badge = confidence_badge_html(confidence)

            st.markdown(f"""
            <div class="result-card">
              <div class="result-label">Predicted Cell Type</div>
              <div class="result-value">{cell_type}</div>
              <div class="result-sub">Class index: {pred_idx} &nbsp;|&nbsp; 8-class classification</div>
              {badge}
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Probability bar chart
            st.markdown("""
            <div class="section-header" style="margin-top:8px;">
              <span class="section-header-icon">📈</span>
              <span class="section-header-text">Class Probabilities</span>
            </div>
            """, unsafe_allow_html=True)

            fig = prob_bar_chart(probas, label_classes)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            # Summary metrics
            st.markdown("<br>", unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Predicted Type", cell_type)
            with m2:
                st.metric("Confidence", f"{confidence*100:.1f}%")
            with m3:
                runner_up_idx = np.argsort(probas)[-2]
                st.metric("Runner-up", label_classes[runner_up_idx])


# ════════════════════════════════════════════
# TAB 2 — BATCH PREDICTION
# ════════════════════════════════════════════
with tab2:
    st.markdown("""
    <div class="section-header">
      <span class="section-header-icon">📂</span>
      <span class="section-header-text">Batch CSV Prediction</span>
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "Upload a CSV file with the **exact same 12 feature columns** as the model was trained on. "
        "The system will predict cell types for every row.",
        icon="ℹ️"
    )

    with st.expander("📋 View required column names"):
        for i, feat in enumerate(feature_names, 1):
            st.code(f"{i:2d}. {feat}")

    uploaded = st.file_uploader("Upload your CSV file", type=["csv"])

    if uploaded:
        try:
            df = pd.read_csv(uploaded)
            st.success(f"✅ Loaded {len(df):,} rows × {len(df.columns)} columns")

            # Check columns
            missing = [f for f in feature_names if f not in df.columns]
            if missing:
                st.error(f"❌ Missing {len(missing)} required column(s):\n" +
                         "\n".join(f"  • {m}" for m in missing))
            else:
                with st.spinner("🔄 Running predictions..."):
                    X = df[feature_names].values
                    preds_idx = model.predict(X)
                    probas_all = model.predict_proba(X)

                    df["Predicted_Cell_Type"]  = label_classes[preds_idx]
                    df["Prediction_Confidence"] = probas_all.max(axis=1).round(4)
                    df["Predicted_Class_Index"] = preds_idx

                st.success(f"✅ Predictions complete for {len(df):,} cells!")

                # Summary stats
                col_a, col_b, col_c = st.columns(3)
                col_a.metric("Total Cells",    f"{len(df):,}")
                col_b.metric("Unique Types",   df["Predicted_Cell_Type"].nunique())
                col_c.metric("Avg Confidence", f"{df['Prediction_Confidence'].mean()*100:.1f}%")

                # Distribution chart
                counts = df["Predicted_Cell_Type"].value_counts()
                fig2, ax2 = plt.subplots(figsize=(8, 3.5))
                fig2.patch.set_facecolor("#111827")
                ax2.set_facecolor("#111827")
                ax2.bar(counts.index, counts.values,
                        color="#3b82f6", edgecolor="none", width=0.6)
                ax2.set_xlabel("Cell Type", color="#64748b", fontsize=11)
                ax2.set_ylabel("Count",     color="#64748b", fontsize=11)
                ax2.tick_params(colors="#94a3b8")
                ax2.spines[['top', 'right', 'left', 'bottom']].set_visible(False)
                ax2.grid(axis='y', color="#1e293b", linewidth=0.5)
                fig2.tight_layout(pad=1.2)
                st.pyplot(fig2, use_container_width=True)
                plt.close(fig2)

                # Preview table
                st.markdown("#### Preview (first 50 rows)")
                show_cols = feature_names[:3] + ["Predicted_Cell_Type",
                                                  "Prediction_Confidence",
                                                  "Predicted_Class_Index"]
                st.dataframe(
                    df[show_cols].head(50).style
                        .background_gradient(subset=["Prediction_Confidence"],
                                              cmap="Blues"),
                    use_container_width=True,
                )

                # Download
                csv_out = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️  Download Results CSV",
                    csv_out,
                    file_name="cellix_predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        except Exception as e:
            st.error(f"Error processing file: {e}")


# ════════════════════════════════════════════
# TAB 3 — MODEL INSIGHTS
# ════════════════════════════════════════════
with tab3:
    st.markdown("""
    <div class="section-header">
      <span class="section-header-icon">📊</span>
      <span class="section-header-text">Model Insights & Explainability</span>
    </div>
    """, unsafe_allow_html=True)

    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        st.markdown("#### 🧠 Model Architecture")
        st.markdown(f"""
        <div class="metric-card">
          <table style="width:100%; color:#94a3b8; font-size:13px; border-collapse:collapse;">
            <tr><td style="padding:6px 0; color:#64748b;">Type</td>
                <td style="padding:6px 0; color:#e2e8f0; font-weight:600;">sklearn Pipeline</td></tr>
            <tr><td style="padding:6px 0; color:#64748b;">Scaler</td>
                <td style="padding:6px 0; color:#e2e8f0; font-weight:600;">StandardScaler</td></tr>
            <tr><td style="padding:6px 0; color:#64748b;">Classifier</td>
                <td style="padding:6px 0; color:#e2e8f0; font-weight:600;">RandomForestClassifier</td></tr>
            <tr><td style="padding:6px 0; color:#64748b;">Input Features</td>
                <td style="padding:6px 0; color:#e2e8f0; font-weight:600;">{len(feature_names)} spatial features</td></tr>
            <tr><td style="padding:6px 0; color:#64748b;">Output Classes</td>
                <td style="padding:6px 0; color:#e2e8f0; font-weight:600;">{len(label_classes)} cell types</td></tr>
            <tr><td style="padding:6px 0; color:#64748b;">Class Labels</td>
                <td style="padding:6px 0; color:#60a5fa; font-weight:600;">{', '.join(label_classes)}</td></tr>
          </table>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### 📐 Feature Statistics")
        rows = []
        for feat in feature_names:
            s = feature_stats[feat]
            rows.append({
                "Feature": short_name(feat),
                "Min":  round(s["min"],  4),
                "Mean": round(s["mean"], 4),
                "Max":  round(s["max"],  4),
            })
        stats_df = pd.DataFrame(rows)
        st.dataframe(stats_df, use_container_width=True, height=340)

    with col_right:
        st.markdown("#### 🎯 Feature Importances")
        fig_imp = feature_importance_chart()
        if fig_imp:
            st.pyplot(fig_imp, use_container_width=True)
            plt.close(fig_imp)
        else:
            st.warning("Could not extract feature importances from this model.")

        st.markdown("#### 🗂️ Class Mapping")
        mapping_df = pd.DataFrame({
            "Index": list(range(len(label_classes))),
            "Cell Type": label_classes,
        })
        st.dataframe(mapping_df, use_container_width=True, height=260)


# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center; color:#334155; font-size:12px; padding:14px 0;
            border-top:1px solid rgba(255,255,255,0.05);">
  🔬 3D Organoid Topology Intelligence &nbsp;|&nbsp;
  RandomForest · StandardScaler · 12 Features · 8 Cell Types &nbsp;|&nbsp;
  Built with Streamlit
</div>
""", unsafe_allow_html=True)
