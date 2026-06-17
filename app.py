"""
app.py — Customer Churn Prediction Dashboard
RV College of Engineering | AI Experiential Learning Project
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib, os, io, sys

sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader import load_from_upload, load_ibm_telco, summarize_dataset, detect_target_column
from src.preprocessor import clean_telco_dataset, preprocess
from src.eda import (plot_churn_distribution, plot_numerical_histograms,
                     plot_categorical_bars, plot_correlation_heatmap, plot_boxplots)
from src.trainer import train_all_models, save_model, MODEL_CONFIGS
from src.evaluator import (evaluate_all, select_best_model, metrics_comparison_df,
                            plot_confusion_matrix, plot_roc_curves, plot_metrics_radar,
                            plot_feature_importance, plot_precision_recall_curves,
                            compute_learning_curve_data, plot_learning_curves)
from src.predictor import predict_batch, predict_single, export_predictions
from src.clv import (compute_clv, compute_revenue_at_risk,
                     plot_revenue_at_risk_gauge, plot_risk_tier_revenue,
                     plot_clv_distribution, plot_clv_vs_churn_scatter,
                     plot_top_at_risk_customers, plot_monthly_charges_by_risk)
from src.feature_engineer import (get_available_features, engineer_features,
                                   plot_new_feature_distributions,
                                   plot_feature_comparison_table, FEATURE_RECIPES)
from src.stats_tests import (chi_square_tests, numerical_tests,
                              plot_significance_chart, plot_effect_sizes)
from src.fairness import (detect_sensitive_attributes, _prepare_groups,
                           compute_group_metrics, compute_disparate_impact,
                           compute_equalized_odds, plot_group_metrics_comparison,
                           plot_fpr_comparison, plot_disparate_impact_chart,
                           plot_equalized_odds, plot_churn_rate_by_group,
                           generate_model_card)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS theme ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');

/* Base Font */
*, body { font-family: 'Outfit', sans-serif; }

/* Main App Background - Premium Dark */
.stApp { 
    background: radial-gradient(circle at top left, #1A1B2F, #0F1117 40%); 
    color: #FFFFFF; 
}

/* Sidebar styling */
section[data-testid="stSidebar"] { 
    background: rgba(19, 21, 31, 0.6); 
    border-right: 1px solid rgba(255, 255, 255, 0.05); 
    backdrop-filter: blur(12px);
}

/* Entrance Animation */
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}

/* Glassmorphism Metric Cards */
.metric-card {
    background: rgba(34, 37, 58, 0.4);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.08); 
    border-radius: 16px;
    padding: 24px; 
    text-align: center; 
    margin-bottom: 16px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
    transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
    animation: fadeUp 0.6s ease-out forwards;
}
.metric-card:hover { 
    transform: translateY(-5px); 
    border-color: rgba(108, 99, 255, 0.5); 
    box-shadow: 0 12px 40px 0 rgba(108, 99, 255, 0.15);
}

.metric-value { 
    font-size: 2.0rem; 
    font-weight: 800; 
    color: #FFFFFF; 
    background: linear-gradient(90deg, #FFFFFF, #B4B4B4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    white-space: nowrap;
}
.metric-label { font-size: 0.95rem; color: #9CA3AF; margin-top: 8px; font-weight: 500; text-transform: uppercase; letter-spacing: 1px; }

/* Dynamic Colors */
.risk-high { color: #FF4B4B; text-shadow: 0 0 10px rgba(255,75,75,0.4); }
.risk-med  { color: #FACA15; text-shadow: 0 0 10px rgba(250,202,21,0.4); }
.risk-low  { color: #10B981; text-shadow: 0 0 10px rgba(16,185,129,0.4); }

/* Gradient Headers */
.gradient-text {
    background: linear-gradient(135deg, #6C63FF 0%, #00F0FF 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
    font-size: 2.5rem;
    margin-bottom: 0.5rem;
}
.sub-header-text {
    color: #9CA3AF;
    font-size: 1.1rem;
    margin-bottom: 2rem;
    font-weight: 300;
}

/* Styled Section Headers */
.section-header {
    font-size: 1.4rem; 
    font-weight: 700; 
    color: #FFFFFF;
    display: flex;
    align-items: center;
    margin: 32px 0 20px;
}
.section-header::before {
    content: '';
    display: inline-block;
    width: 6px;
    height: 24px;
    background: linear-gradient(180deg, #6C63FF, #00F0FF);
    border-radius: 4px;
    margin-right: 12px;
}

/* Premium Glowing Buttons */
.stButton>button {
    background: linear-gradient(135deg, #6C63FF, #4338CA);
    color: white; 
    border: none; 
    border-radius: 12px;
    padding: 12px 28px; 
    font-weight: 600; 
    font-size: 1.05rem;
    width: 100%;
    transition: all 0.3s ease;
    box-shadow: 0 4px 15px rgba(108, 99, 255, 0.4);
}
.stButton>button:hover { 
    transform: translateY(-2px) scale(1.02); 
    box-shadow: 0 8px 25px rgba(108, 99, 255, 0.6); 
}

/* Badges */
.badge {
    display:inline-block; 
    padding: 6px 14px; 
    border-radius: 20px;
    font-size: 0.85rem; 
    font-weight: 700;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}

/* Customizing Streamlit Tabs */
div[data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(255,255,255,0.03);
    padding: 8px;
    border-radius: 12px;
}
div[data-baseweb="tab"] {
    background: transparent;
    border: none !important;
    border-radius: 8px;
}
div[data-baseweb="tab"][aria-selected="true"] {
    background: rgba(108, 99, 255, 0.2);
}
/* ── Sidebar Navigation Buttons ─────────────────────────── */
.nav-btn {
    display: flex;
    align-items: center;
    gap: 12px;
    width: 100%;
    padding: 13px 16px;
    margin-bottom: 6px;
    border-radius: 12px;
    font-size: 0.95rem;
    font-weight: 500;
    color: #9CA3AF;
    cursor: pointer;
    transition: all 0.25s ease;
    border: 1px solid transparent;
    background: transparent;
    text-decoration: none;
}
.nav-btn:hover {
    background: rgba(108, 99, 255, 0.1);
    color: #FFFFFF;
    border-color: rgba(108, 99, 255, 0.25);
    transform: translateX(4px);
}
.nav-btn.active {
    background: linear-gradient(135deg, rgba(108,99,255,0.25), rgba(0,240,255,0.1));
    color: #FFFFFF;
    border-color: rgba(108, 99, 255, 0.5);
    box-shadow: 0 0 18px rgba(108, 99, 255, 0.2), inset 0 0 12px rgba(108,99,255,0.05);
    font-weight: 700;
}
.nav-icon { font-size: 1.15rem; }
.nav-label { flex: 1; }
.nav-dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: linear-gradient(135deg, #6C63FF, #00F0FF);
    box-shadow: 0 0 6px rgba(108,99,255,0.8);
}
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
for key in ["df","target_col","prep","models","metrics","best_model"]:
    if key not in st.session_state:
        st.session_state[key] = None

# ── Sidebar ───────────────────────────────────────────────────────────────────
NAV_PAGES = [
    ("📥", "Data Ingestion"),
    ("📊", "EDA"),
    ("🧪", "Statistical Tests"),
    ("🛠️", "Feature Engineering"),
    ("🤖", "Model Training"),
    ("📈", "Evaluation"),
    ("🔮", "Predictions"),
    ("⚖️", "Responsible AI"),
    ("💰", "Revenue Impact"),
]

if "page" not in st.session_state:
    st.session_state.page = "Data Ingestion"

with st.sidebar:
    st.markdown("""
    <div style='padding: 8px 4px 20px; text-align:center;'>
        <div style='font-size:2.2rem;'>🛡️</div>
        <div style='font-size:1.3rem; font-weight:800; background: linear-gradient(135deg, #6C63FF, #00F0FF); -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>ChurnShield AI</div>
        <div style='font-size:0.75rem; color:#6B7280; margin-top:4px; letter-spacing:1px; text-transform:uppercase;'>RV College of Engineering · ELP 2026</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='font-size:0.7rem; color:#4B5563; text-transform:uppercase; letter-spacing:1.5px; padding: 0 4px 8px; font-weight:600;'>NAVIGATE</div>", unsafe_allow_html=True)

    for icon, label in NAV_PAGES:
        is_active = st.session_state.page == label
        if st.sidebar.button(
            f"{icon}  {label}",
            key=f"nav_{label}",
            use_container_width=True,
        ):
            st.session_state.page = label
            st.rerun()

    # Inject active style via JS workaround using markdown
    active_label = st.session_state.page
    st.markdown(f"""
    <style>
    div[data-testid="stSidebarContent"] div[data-testid="stButton"] button[key="nav_{active_label}"] {{
        background: linear-gradient(135deg, rgba(108,99,255,0.25), rgba(0,240,255,0.1)) !important;
        border-color: rgba(108, 99, 255, 0.5) !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }}
    div[data-testid="stSidebarContent"] div[data-testid="stButton"] button[kind="secondary"] {{
        background: transparent;
        border: 1px solid transparent;
        border-radius: 12px;
        color: #9CA3AF;
        font-weight: 500;
        font-size: 0.95rem;
        text-align: left;
        padding: 13px 16px;
        transition: all 0.25s ease;
        margin-bottom: 4px;
    }}
    div[data-testid="stSidebarContent"] div[data-testid="stButton"] button[kind="secondary"]:hover {{
        background: rgba(108, 99, 255, 0.1) !important;
        border-color: rgba(108, 99, 255, 0.3) !important;
        color: #FFFFFF !important;
        transform: translateX(4px);
    }}
    </style>
    """, unsafe_allow_html=True)

    st.divider()

    if st.session_state.df is not None:
        df = st.session_state.df
        target_col = st.session_state.target_col
        if target_col and target_col in df.columns:
            try:
                if pd.api.types.is_numeric_dtype(df[target_col]):
                    n_churn = int((df[target_col] == 1).sum())
                elif pd.api.types.is_bool_dtype(df[target_col]):
                    n_churn = int(df[target_col].sum())
                else:
                    valid_churn_labels = ['yes', 'true', '1', '1.0', 'churn']
                    n_churn = int(df[target_col].astype(str).str.lower().str.strip().isin(valid_churn_labels).sum())
            except Exception:
                n_churn = 0
        else:
            n_churn = 0
        st.metric("Total Records", f"{len(df):,}")
        st.metric("Churn Rate", f"{n_churn/len(df)*100:.1f}%" if len(df) > 0 else "0.0%")
        st.metric("Features", str(len(df.columns)-1))

page = st.session_state.page

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Data Ingestion
# ══════════════════════════════════════════════════════════════════════════════
if page == "Data Ingestion":
    st.markdown("""
        <div class='gradient-text'>Data Hub</div>
        <div class='sub-header-text'>Import and inspect your customer dataset to begin identifying churn risks.</div>
    """, unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["⬆️ Upload Your Dataset", "🏢 IBM Telco Dataset"])

    with tab1:
        uploaded = st.file_uploader("Upload CSV or Excel file", type=["csv","xlsx","xls"])
        if uploaded:
            df = load_from_upload(uploaded)
            st.session_state.df = df
            st.success(f"Loaded {len(df):,} rows × {len(df.columns)} columns")

    with tab2:
        if st.button("📥 Load IBM Telco Dataset"):
            with st.spinner("Downloading IBM Telco dataset…"):
                df = load_ibm_telco()
                df = clean_telco_dataset(df)
                st.session_state.df = df
            st.success(f"Loaded {len(df):,} rows × {len(df.columns)} columns")

    if st.session_state.df is not None:
        df = st.session_state.df
        summary = summarize_dataset(df)
        auto_target = detect_target_column(df)

        st.divider()
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Rows", f"{summary['rows']:,}")
        c2.metric("Columns", summary['columns'])
        c3.metric("Missing Values", summary['missing_values'])
        c4.metric("Missing %", f"{summary['missing_pct']}%")

        st.markdown('<div class="section-header">Target Column</div>', unsafe_allow_html=True)
        target = st.selectbox("Select target column", df.columns.tolist(),
                              index=df.columns.tolist().index(auto_target) if auto_target else 0)
        st.session_state.target_col = target

        st.markdown('<div class="section-header">Data Preview</div>', unsafe_allow_html=True)
        st.dataframe(df.head(100), use_container_width=True)

        st.markdown('<div class="section-header">Column Types</div>', unsafe_allow_html=True)
        col_df = pd.DataFrame({"Column": df.columns,
                                "Type": df.dtypes.astype(str).values,
                                "Nulls": df.isnull().sum().values,
                                "Unique": df.nunique().values})
        st.dataframe(col_df, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "EDA":
    st.markdown("""
        <div class='gradient-text'>Data Explorer</div>
        <div class='sub-header-text'>Interactive visual analysis of the customer features and churn drivers.</div>
    """, unsafe_allow_html=True)

    if st.session_state.df is None:
        st.warning("Please load a dataset first.")
    else:
        df = st.session_state.df
        target = st.session_state.target_col

        # Encode target for EDA if needed
        df_eda = df.copy()
        if df_eda[target].dtype == object:
            df_eda[target] = (df_eda[target].str.lower() == "yes").astype(int)

        t1,t2,t3,t4,t5 = st.tabs(["🥧 Distribution","📉 Histograms","🏷️ Categoricals","🔥 Correlation","📦 Box Plots"])

        with t1:
            st.plotly_chart(plot_churn_distribution(df_eda, target), use_container_width=True)
        with t2:
            st.plotly_chart(plot_numerical_histograms(df_eda, target), use_container_width=True)
        with t3:
            figs = plot_categorical_bars(df, target)
            cols = st.columns(2)
            for i,(col_name,fig) in enumerate(figs):
                cols[i%2].plotly_chart(fig, use_container_width=True)
        with t4:
            st.plotly_chart(plot_correlation_heatmap(df_eda, target), use_container_width=True)
        with t5:
            st.plotly_chart(plot_boxplots(df_eda, target), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Model Training
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Model Training":
    st.markdown("""
        <div class='gradient-text'>AI Training Engine</div>
        <div class='sub-header-text'>Configure and train powerful machine learning models on your dataset.</div>
    """, unsafe_allow_html=True)

    if st.session_state.df is None:
        st.warning("Please load a dataset first.")
    else:
        df = st.session_state.df
        target = st.session_state.target_col

        with st.expander("⚙️ Training Configuration", expanded=True):
            c1,c2,c3 = st.columns(3)
            apply_smote = c1.checkbox("Apply SMOTE", value=True)
            tune = c2.checkbox("Hyperparameter Tuning", value=True)
            test_size = c3.slider("Test Split %", 10, 40, 20) / 100

            models_to_train = st.multiselect(
                "Models to train",
                list(MODEL_CONFIGS.keys()),
                default=list(MODEL_CONFIGS.keys()),
            )

        if st.button("🚀 Start Training"):
            with st.spinner("Preprocessing data…"):
                prep = preprocess(df, target, apply_smote=apply_smote, test_size=test_size)
                st.session_state.prep = prep

            progress = st.progress(0)
            status = st.empty()
            trained = {}
            total = len(models_to_train)

            for i, name in enumerate(models_to_train):
                status.info(f"Training {name}… ({i+1}/{total})")
                from src.trainer import train_model
                result = train_model(name, prep["X_train"], prep["y_train"], tune=tune)
                trained[name] = result
                save_model(result)
                progress.progress((i+1)/total)

            st.session_state.models = trained
            status.success("✅ All models trained and saved!")

            # Show CV scores
            rows = [{"Model": n, "CV ROC-AUC": r.get("cv_score","—"), "Best Params": str(r.get("best_params",{}))}
                    for n,r in trained.items()]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Evaluation
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Evaluation":
    st.markdown("""
        <div class='gradient-text'>Model Evaluation</div>
        <div class='sub-header-text'>Analyze and compare the predictive performance of your trained AI models.</div>
    """, unsafe_allow_html=True)

    if st.session_state.models is None:
        st.warning("Train models first.")
    else:
        models = st.session_state.models
        prep   = st.session_state.prep

        if st.session_state.metrics is None:
            metrics = evaluate_all(models, prep["X_test"], prep["y_test"])
            best    = select_best_model(metrics)
            st.session_state.metrics    = metrics
            st.session_state.best_model = best
        else:
            metrics = st.session_state.metrics
            best    = st.session_state.best_model

        st.success(f"🏆 Best Model: **{best}**")

        # Summary table
        st.markdown('<div class="section-header">Metrics Comparison</div>', unsafe_allow_html=True)
        mdf = metrics_comparison_df(metrics)
        st.dataframe(mdf.style.highlight_max(color="#2E2B5E", axis=0), use_container_width=True)

        # Radar
        st.plotly_chart(plot_metrics_radar(metrics), use_container_width=True)

        # Per-model detail
        st.markdown('<div class="section-header">Per-Model Detail</div>', unsafe_allow_html=True)
        sel = st.selectbox("Select model", list(models.keys()))
        m   = metrics[sel]
        c1,c2,c3,c4,c5 = st.columns(5)
        for col, label, val in zip(
            [c1,c2,c3,c4,c5],
            ["Accuracy","Precision","Recall","F1","ROC-AUC"],
            [m["accuracy"],m["precision"],m["recall"],m["f1"],m["roc_auc"]],
        ):
            color = "#43D9AD" if val >= 0.80 else "#FFB347" if val >= 0.70 else "#FF6584"
            col.markdown(f'<div class="metric-card"><div class="metric-value" style="color:{color}">{val:.2%}</div><div class="metric-label">{label}</div></div>', unsafe_allow_html=True)

        tc1, tc2 = st.columns(2)
        with tc1:
            st.plotly_chart(plot_confusion_matrix(prep["y_test"], m["y_pred"], sel), use_container_width=True)
        with tc2:
            st.plotly_chart(plot_roc_curves(models, metrics, prep["y_test"]), use_container_width=True)

        # Precision-Recall Curves
        st.markdown('<div class="section-header">Precision-Recall Analysis</div>', unsafe_allow_html=True)
        st.plotly_chart(plot_precision_recall_curves(models, metrics, prep["y_test"]), use_container_width=True)

        # Feature importance
        model_obj = models[sel]["model"]
        if hasattr(model_obj, "feature_importances_"):
            fi = model_obj.feature_importances_
            st.plotly_chart(plot_feature_importance(prep["feature_names"], fi, sel), use_container_width=True)
        elif hasattr(model_obj, "coef_"):
            fi = np.abs(model_obj.coef_[0])
            st.plotly_chart(plot_feature_importance(prep["feature_names"], fi, sel), use_container_width=True)

        # Learning Curves
        st.markdown('<div class="section-header">Learning Curves</div>', unsafe_allow_html=True)
        st.caption("Shows how model performance changes with training data size. Helps detect overfitting.")
        if st.button("📉 Compute Learning Curve", key="lc_btn"):
            with st.spinner(f"Computing learning curve for {sel}… (this may take a moment)"):
                lc_data = compute_learning_curve_data(
                    model_obj, prep["X_train"], prep["y_train"], cv=5, n_points=8
                )
            st.plotly_chart(plot_learning_curves(lc_data, sel), use_container_width=True)

        # ── Acceptance Criteria Validation ─────────────────────
        st.markdown('<div class="section-header">Acceptance Criteria Validation</div>', unsafe_allow_html=True)
        st.caption("Checking the best model against the project's documented performance targets.")

        best_m = metrics[best]
        acceptance_criteria = [
            ("Accuracy", best_m["accuracy"], 0.70),
            ("Recall", best_m["recall"], 0.75),
            ("ROC-AUC", best_m["roc_auc"] or 0, 0.80),
            ("F1 Score", best_m["f1"], 0.60),
        ]
        ac_cols = st.columns(4)
        all_pass = True
        for col_ac, (label, actual, target_val) in zip(ac_cols, acceptance_criteria):
            passed = actual >= target_val
            if not passed:
                all_pass = False
            icon = "✅" if passed else "❌"
            color = "#43D9AD" if passed else "#FF6584"
            col_ac.markdown(f"""
            <div class="metric-card" style="border-color:{color}">
                <div style="font-size:1.5rem;">{icon}</div>
                <div class="metric-value" style="color:{color}">{actual:.2%}</div>
                <div class="metric-label">{label}</div>
                <div style="font-size:0.8rem; color:#9CA3AF; margin-top:6px;">Target: ≥ {target_val:.0%}</div>
            </div>
            """, unsafe_allow_html=True)

        if all_pass:
            st.success(f"🎯 **{best}** meets ALL acceptance criteria!")
        else:
            st.warning(f"⚠️ **{best}** does not meet all acceptance criteria. Consider tuning hyperparameters or adding more features.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Statistical Tests
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Statistical Tests":
    st.markdown("""
        <div class='gradient-text'>Statistical Tests</div>
        <div class='sub-header-text'>Validate feature significance with hypothesis testing before training models.</div>
    """, unsafe_allow_html=True)

    if st.session_state.df is None:
        st.warning("Please load a dataset first.")
    else:
        df = st.session_state.df
        target = st.session_state.target_col

        alpha = st.slider("Significance Level (α)", 0.001, 0.10, 0.05, 0.005,
                          help="Features with p-value < α are considered statistically significant.")

        with st.spinner("Running statistical tests…"):
            chi_df = chi_square_tests(df, target, alpha=alpha)
            num_df = numerical_tests(df, target, alpha=alpha)

        # ── KPI Summary ───────────────────────────────────
        total_features = len(chi_df) + len(num_df)
        sig_cat = len(chi_df[chi_df["Significant"] == "✅ Yes"]) if not chi_df.empty else 0
        sig_num = len(num_df[num_df["Significant"] == "✅ Yes"]) if not num_df.empty else 0
        sig_total = sig_cat + sig_num

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Features Tested", total_features)
        k2.metric("Significant Features", sig_total)
        k3.metric("Categorical (Chi²)", f"{sig_cat}/{len(chi_df)}" if not chi_df.empty else "0")
        k4.metric("Numerical (t-test)", f"{sig_num}/{len(num_df)}" if not num_df.empty else "0")

        # ── Significance Chart ─────────────────────────────
        st.markdown('<div class="section-header">Significance Overview</div>', unsafe_allow_html=True)
        st.plotly_chart(plot_significance_chart(chi_df, num_df, alpha), use_container_width=True)

        # ── Effect Sizes ───────────────────────────────────
        st.markdown('<div class="section-header">Effect Sizes</div>', unsafe_allow_html=True)
        st.caption("Effect size measures the practical significance of a feature’s relationship with churn.")
        st.plotly_chart(plot_effect_sizes(chi_df, num_df), use_container_width=True)

        # ── Detailed Results Tables ────────────────────────
        tab_cat, tab_num = st.tabs(["🏷️ Categorical (Chi-Square)", "📊 Numerical (T-Test & Mann-Whitney)"])

        with tab_cat:
            if chi_df.empty:
                st.info("No categorical features found.")
            else:
                st.markdown("**Chi-Square Test of Independence** — Tests whether the distribution of a categorical feature differs significantly between churn and non-churn groups.")
                st.dataframe(
                    chi_df.style.format({"P-Value": "{:.2e}", "Cramér's V": "{:.4f}"}),
                    use_container_width=True, hide_index=True,
                )

        with tab_num:
            if num_df.empty:
                st.info("No numerical features found.")
            else:
                st.markdown("**Welch’s T-Test & Mann-Whitney U** — Tests whether the mean/distribution of a numerical feature differs significantly between churn and non-churn groups.")
                st.dataframe(
                    num_df.style.format({
                        "T-Test P-Value": "{:.2e}",
                        "Mann-Whitney P-Value": "{:.2e}",
                        "Cohen's d": "{:.3f}",
                    }),
                    use_container_width=True, hide_index=True,
                )

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Feature Engineering
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Feature Engineering":
    st.markdown("""
        <div class='gradient-text'>Feature Engineering</div>
        <div class='sub-header-text'>Create powerful derived features from your raw data to improve model performance.</div>
    """, unsafe_allow_html=True)

    if st.session_state.df is None:
        st.warning("Please load a dataset first.")
    else:
        df = st.session_state.df
        target = st.session_state.target_col

        available = get_available_features(df)

        if not available:
            st.error("No feature recipes are applicable to your dataset columns.")
        else:
            # ── Feature Selection ─────────────────────────────
            st.markdown('<div class="section-header">Available Feature Recipes</div>', unsafe_allow_html=True)

            # Display recipes as a table
            recipe_rows = []
            for name, recipe in available.items():
                recipe_rows.append({
                    "Feature": name,
                    "Category": recipe["category"],
                    "Description": recipe["description"],
                    "Requires": ", ".join(recipe["requires"]) if recipe["requires"] else "auto-detected",
                })
            st.dataframe(pd.DataFrame(recipe_rows), use_container_width=True, hide_index=True)

            selected = st.multiselect(
                "Select features to create",
                list(available.keys()),
                default=list(available.keys()),
                key="fe_select",
            )

            if selected and st.button("🛠️ Apply Feature Engineering"):
                with st.spinner("Engineering features…"):
                    df_before = df.copy()
                    df_after = engineer_features(df, selected)
                    st.session_state.df = df_after

                st.success(f"✅ Created {len(selected)} new features! Dataset now has {len(df_after.columns)} columns.")

                # ── Summary Stats ─────────────────────────────────
                st.markdown('<div class="section-header">New Feature Statistics</div>', unsafe_allow_html=True)
                summary_df = plot_feature_comparison_table(df_before, df_after, selected)
                st.dataframe(
                    summary_df.style.format({
                        "Mean": "{:.2f}", "Std": "{:.2f}",
                        "Min": "{:.2f}", "Max": "{:.2f}",
                    }, na_rep="—"),
                    use_container_width=True, hide_index=True,
                )

                # ── Distribution Charts ───────────────────────────
                numeric_new = [f for f in selected if f in df_after.columns
                               and pd.to_numeric(df_after[f], errors="coerce").notna().any()]
                if numeric_new:
                    st.markdown('<div class="section-header">Engineered Feature Distributions</div>', unsafe_allow_html=True)
                    st.plotly_chart(
                        plot_new_feature_distributions(df_after, numeric_new, target),
                        use_container_width=True,
                    )

                # ── Updated Data Preview ───────────────────────────
                st.markdown('<div class="section-header">Updated Dataset Preview</div>', unsafe_allow_html=True)
                st.dataframe(df_after.head(50), use_container_width=True)

                k1, k2, k3 = st.columns(3)
                k1.metric("Columns Before", len(df_before.columns))
                k2.metric("Columns After", len(df_after.columns))
                k3.metric("New Features", len(selected))

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Predictions
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Predictions":
    st.markdown("""
        <div class='gradient-text'>Prediction Center</div>
        <div class='sub-header-text'>Run batch predictions or analyze individual customers to assign risk tiers.</div>
    """, unsafe_allow_html=True)

    if st.session_state.models is None:
        st.warning("Train models first.")
    else:
        models = st.session_state.models
        prep   = st.session_state.prep
        best   = st.session_state.best_model or list(models.keys())[0]
        sel_model = st.selectbox("Model", list(models.keys()), index=list(models.keys()).index(best))
        model_obj = models[sel_model]["model"]

        tab1, tab2 = st.tabs(["📋 Batch Prediction", "👤 Single Customer"])

        with tab1:
            uploaded = st.file_uploader("Upload CSV for batch prediction", type=["csv","xlsx"])
            if uploaded:
                from src.data_loader import load_from_upload
                batch_df = load_from_upload(uploaded)
                st.dataframe(batch_df.head(), use_container_width=True)
                if st.button("🔮 Predict Batch"):
                    result_df = predict_batch(
                        model_obj, prep["scaler"], prep["feature_names"],
                        batch_df, encoders=prep["encoders"]
                    )
                    st.dataframe(result_df, use_container_width=True)
                    csv = result_df.to_csv(index=False)
                    st.download_button("⬇️ Download Predictions", csv, "predictions.csv", "text/csv")

            st.divider()
            st.markdown("**Or predict on the loaded test set:**")
            if st.button("🔮 Predict Test Set"):
                df_raw = st.session_state.df.copy()
                target = st.session_state.target_col
                result_df = predict_batch(
                    model_obj, prep["scaler"], prep["feature_names"],
                    df_raw, target_col=target, encoders=prep["encoders"]
                )
                # KPIs
                high = (result_df["RiskTier"]=="High").sum()
                med  = (result_df["RiskTier"]=="Medium").sum()
                low  = (result_df["RiskTier"]=="Low").sum()
                k1,k2,k3 = st.columns(3)
                k1.metric("🔴 High Risk", high)
                k2.metric("🟡 Medium Risk", med)
                k3.metric("🟢 Low Risk", low)
                st.dataframe(result_df, use_container_width=True)
                csv = result_df.to_csv(index=False)
                st.download_button("⬇️ Export CSV", csv, "churn_predictions.csv","text/csv")

        with tab2:
            st.info("Fill in customer details for an individual churn probability estimate.")
            feature_names = prep["feature_names"]
            encoders      = prep["encoders"]
            df_sample     = st.session_state.df

            input_dict = {}
            cols = st.columns(3)
            for i, feat in enumerate(feature_names):
                col = cols[i % 3]
                if feat in encoders:
                    classes = encoders[feat].classes_.tolist()
                    input_dict[feat] = col.selectbox(feat, classes, key=f"sp_{feat}")
                else:
                    mn = float(df_sample[feat].min()) if feat in df_sample else 0.0
                    mx = float(df_sample[feat].max()) if feat in df_sample else 100.0
                    input_dict[feat] = col.number_input(feat, value=float((mn+mx)/2),
                                                         min_value=mn, max_value=mx, key=f"sp_{feat}")

            if st.button("🔮 Predict This Customer"):
                result = predict_single(model_obj, prep["scaler"], feature_names, input_dict, encoders)
                prob   = result["probability"]
                risk   = result["risk_tier"]
                color  = {"High":"#FF6584","Medium":"#FFB347","Low":"#43D9AD"}[risk]
                st.markdown(f"""
                <div class="metric-card" style="border-color:{color}">
                  <div class="metric-value" style="color:{color}">{prob:.1%}</div>
                  <div class="metric-label">Churn Probability</div>
                  <br>
                  <span class="badge" style="background:{color}22;color:{color}">{result['risk_label']}</span>
                </div>
                """, unsafe_allow_html=True)



# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Responsible AI
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Responsible AI":
    st.markdown("""
        <div class='gradient-text'>Responsible AI</div>
        <div class='sub-header-text'>Evaluate model fairness, detect bias, and document ethical considerations.</div>
    """, unsafe_allow_html=True)

    if st.session_state.models is None:
        st.warning("Train models first to run fairness analysis.")
    else:
        models = st.session_state.models
        prep   = st.session_state.prep
        best   = st.session_state.best_model or list(models.keys())[0]
        df_raw = st.session_state.df
        target = st.session_state.target_col

        # ── Model & Attribute Selection ────────────────────────
        rai_c1, rai_c2 = st.columns(2)
        sel_model = rai_c1.selectbox(
            "Model to analyze",
            list(models.keys()),
            index=list(models.keys()).index(best),
            key="rai_model",
        )
        model_obj = models[sel_model]["model"]

        sensitive_attrs = detect_sensitive_attributes(df_raw)
        if not sensitive_attrs:
            st.info("No sensitive attributes (Gender, SeniorCitizen, Age) found in the dataset.")
        else:
            sel_attr = rai_c2.selectbox(
                "Sensitive attribute",
                sensitive_attrs,
                key="rai_attr",
            )

            # ── Prepare predictions on raw data ────────────────
            from src.predictor import predict_batch
            pred_df = predict_batch(
                model_obj, prep["scaler"], prep["feature_names"],
                df_raw.copy(), target_col=target, encoders=prep["encoders"],
            )

            # Encode actual target
            if pd.api.types.is_numeric_dtype(pred_df[target]):
                y_true = pred_df[target].astype(int).values
            else:
                y_true = (pred_df[target].astype(str).str.lower() == "yes").astype(int).values
            y_pred = pred_df["ChurnPrediction"].values
            groups = _prepare_groups(pred_df, sel_attr)

            # ── Actual Churn Rate by Group ─────────────────────
            st.markdown('<div class="section-header">Data Distribution by Group</div>', unsafe_allow_html=True)
            dc1, dc2 = st.columns([2, 1])
            with dc1:
                st.plotly_chart(
                    plot_churn_rate_by_group(df_raw, sel_attr, target),
                    use_container_width=True,
                )
            with dc2:
                group_counts = groups.value_counts().reset_index()
                group_counts.columns = ["Group", "Count"]
                group_counts["Pct"] = (group_counts["Count"] / group_counts["Count"].sum() * 100).round(1)
                st.dataframe(group_counts, use_container_width=True, hide_index=True)

            # ── Fairness Metrics ───────────────────────────────
            st.markdown('<div class="section-header">Fairness Metrics</div>', unsafe_allow_html=True)

            group_metrics = compute_group_metrics(y_true, y_pred, groups)
            di_results = compute_disparate_impact(y_pred, groups)
            eo_df = compute_equalized_odds(y_true, y_pred, groups)

            # KPI summary
            if len(group_metrics) >= 2:
                acc_gap = group_metrics["Accuracy"].max() - group_metrics["Accuracy"].min()
                recall_gap = group_metrics["Recall"].max() - group_metrics["Recall"].min()
                fpr_gap = group_metrics["FPR"].max() - group_metrics["FPR"].min()

                fk1, fk2, fk3, fk4 = st.columns(4)
                fk1.metric("Groups Analyzed", len(group_metrics))

                fair_color = "#43D9AD" if acc_gap < 0.05 else "#FFB347" if acc_gap < 0.10 else "#FF6584"
                fk2.metric("Accuracy Gap", f"{acc_gap:.3f}")
                fk3.metric("Recall Gap", f"{recall_gap:.3f}")
                fk4.metric("FPR Gap", f"{fpr_gap:.3f}")

            # Detailed metrics table
            st.dataframe(
                group_metrics.style.format({
                    "Accuracy": "{:.2%}", "Precision": "{:.2%}",
                    "Recall": "{:.2%}", "F1": "{:.2%}", "FPR": "{:.2%}",
                    "Actual Churn Rate": "{:.2%}", "Predicted Churn Rate": "{:.2%}",
                }),
                use_container_width=True, hide_index=True,
            )

            # ── Charts ─────────────────────────────────────────
            tab_perf, tab_fpr, tab_di, tab_eo = st.tabs([
                "📊 Performance", "🎯 False Positive Rate",
                "⚖️ Disparate Impact", "🔄 Equalized Odds",
            ])

            with tab_perf:
                st.plotly_chart(
                    plot_group_metrics_comparison(group_metrics, sel_attr),
                    use_container_width=True,
                )

            with tab_fpr:
                st.plotly_chart(
                    plot_fpr_comparison(group_metrics, sel_attr),
                    use_container_width=True,
                )
                st.caption(
                    "**False Positive Rate (FPR)** = proportion of non-churners incorrectly predicted as churners. "
                    "A higher FPR for one group means that group is unfairly flagged more often."
                )

            with tab_di:
                st.plotly_chart(
                    plot_disparate_impact_chart(di_results, sel_attr),
                    use_container_width=True,
                )
                st.caption(
                    "**Disparate Impact Ratio** measures whether the model's favorable outcomes (predicted as non-churn) "
                    "are distributed equitably. A ratio between **0.80 and 1.25** is considered fair (4/5ths rule)."
                )

            with tab_eo:
                st.plotly_chart(
                    plot_equalized_odds(eo_df, sel_attr),
                    use_container_width=True,
                )
                st.caption(
                    "**Equalized Odds** requires that TPR (Recall) and FPR are equal across groups. "
                    "Small gaps indicate the model treats groups similarly."
                )

        # ── Ethical Considerations Panel ───────────────────────
        st.markdown('<div class="section-header">Ethical Considerations</div>', unsafe_allow_html=True)

        eth_c1, eth_c2 = st.columns(2)
        with eth_c1:
            st.markdown("""
            #### 🛡️ Bias Awareness & Mitigation
            - **Class Imbalance:** Addressed using **SMOTE** (Synthetic Minority Oversampling) and `class_weight="balanced"` in Logistic Regression and Random Forest.
            - **Demographic Monitoring:** Fairness metrics (Disparate Impact, Equalized Odds, FPR parity) are computed across Gender and SeniorCitizen groups.
            - **Feature Selection:** Sensitive attributes are monitored but not excluded — their removal could reduce accuracy without improving fairness.

            #### 🔒 Privacy & Data Protection
            - **Customer IDs** are dropped before model training — no personally identifiable information is used as a feature.
            - **No external data linkage** — the model only uses features present in the uploaded dataset.
            - Data is processed **in-session only** and is not stored persistently on any server.
            """)

        with eth_c2:
            st.markdown("""
            #### 👥 Human Oversight & Deployment
            - **Human-in-the-loop:** All churn predictions are decision-support tools. Retention actions should be reviewed by customer success managers before execution.
            - **Periodic Retraining:** The model should be retrained quarterly (or when data drift is detected) to maintain accuracy.
            - **Monitoring:** Track prediction distributions over time to detect concept drift or emerging biases.

            #### ⚠️ Limitations & Potential Harms
            - **False Positives:** Flagging loyal customers as churn risks could lead to unnecessary interventions and poor customer experience.
            - **False Negatives:** Missing actual churners means lost retention opportunities.
            - **Historical Bias:** The model learns from past data, which may reflect existing biases in business practices or pricing strategies.
            - **Generalization:** Performance may degrade on customer populations significantly different from the training data.
            """)

        # ── Model Card ─────────────────────────────────────────
        if st.session_state.models is not None and st.session_state.metrics is not None:
            st.markdown('<div class="section-header">Model Card</div>', unsafe_allow_html=True)
            best_metrics = st.session_state.metrics.get(best, {})
            dataset_info = {
                "name": "Customer Churn Dataset",
                "rows": len(df_raw) if df_raw is not None else "—",
                "cols": len(df_raw.columns) - 1 if df_raw is not None else "—",
                "test_pct": "20",
            }
            card_md = generate_model_card(best, best_metrics, dataset_info)
            st.markdown(card_md, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE: Revenue Impact (CLV)
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Revenue Impact":
    st.markdown("""
        <div class='gradient-text'>Revenue Impact</div>
        <div class='sub-header-text'>Quantify the financial impact of churn using Customer Lifetime Value analysis.</div>
    """, unsafe_allow_html=True)

    if st.session_state.models is None:
        st.warning("Train models first to generate churn predictions for CLV analysis.")
    else:
        models = st.session_state.models
        prep   = st.session_state.prep
        best   = st.session_state.best_model or list(models.keys())[0]
        df_raw = st.session_state.df.copy()
        target = st.session_state.target_col

        # ── Model picker & CLV config ─────────────────────────
        with st.expander("⚙️ CLV Configuration", expanded=True):
            cfg1, cfg2 = st.columns(2)
            sel_model = cfg1.selectbox(
                "Model for predictions",
                list(models.keys()),
                index=list(models.keys()).index(best),
                key="clv_model_sel",
            )
            avg_lifespan = cfg2.slider(
                "Avg Customer Lifespan (months)", 12, 120, 60, step=6,
                help="Used to project remaining and total CLV.",
            )

        model_obj = models[sel_model]["model"]

        # ── Run predictions on full dataset ───────────────────
        with st.spinner("Running predictions & computing CLV…"):
            pred_df = predict_batch(
                model_obj, prep["scaler"], prep["feature_names"],
                df_raw, target_col=target, encoders=prep["encoders"],
            )
            clv_df = compute_clv(pred_df, avg_lifespan_months=avg_lifespan)
            rev_metrics = compute_revenue_at_risk(clv_df)

        if not rev_metrics:
            st.error("Could not compute revenue metrics. Ensure the dataset has MonthlyCharges / TotalCharges columns.")
        else:
            # ── KPI Row ───────────────────────────────────────
            st.markdown('<div class="section-header">Key Revenue Metrics</div>', unsafe_allow_html=True)
            k1, k2, k3, k4 = st.columns(4)

            k1.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">${rev_metrics['total_historical_revenue']:,.0f}</div>
                <div class="metric-label">Historical Revenue</div>
            </div>
            """, unsafe_allow_html=True)

            k2.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">${rev_metrics['total_remaining_clv']:,.0f}</div>
                <div class="metric-label">Remaining CLV</div>
            </div>
            """, unsafe_allow_html=True)

            loss_color = "#FF6584" if rev_metrics['pct_at_risk'] > 25 else "#FFB347" if rev_metrics['pct_at_risk'] > 10 else "#43D9AD"
            k3.markdown(f"""
            <div class="metric-card" style="border-color:{loss_color}">
                <div class="metric-value" style="color:{loss_color}">${rev_metrics['total_expected_loss']:,.0f}</div>
                <div class="metric-label">Expected Revenue Loss</div>
            </div>
            """, unsafe_allow_html=True)

            k4.markdown(f"""
            <div class="metric-card" style="border-color:{loss_color}">
                <div class="metric-value" style="color:{loss_color}">{rev_metrics['pct_at_risk']:.1f}%</div>
                <div class="metric-label">Revenue at Risk</div>
            </div>
            """, unsafe_allow_html=True)

            # ── Risk Tier Summary Cards ───────────────────────
            st.markdown('<div class="section-header">Risk Tier Breakdown</div>', unsafe_allow_html=True)
            t1, t2, t3 = st.columns(3)
            tier_colors = {"High": "#FF6584", "Medium": "#FFB347", "Low": "#43D9AD"}
            tier_icons  = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}

            for col, tier in zip([t1, t2, t3], ["High", "Medium", "Low"]):
                info = rev_metrics["risk_breakdown"][tier]
                col.markdown(f"""
                <div class="metric-card" style="border-color:{tier_colors[tier]}">
                    <div style="font-size:1.6rem;">{tier_icons[tier]}</div>
                    <div style="font-size:1.1rem; font-weight:700; color:{tier_colors[tier]}; margin:4px 0;">{tier} Risk</div>
                    <div style="font-size:2rem; font-weight:800; color:#FFF;">{info['count']}</div>
                    <div class="metric-label">Customers</div>
                    <div style="margin-top:10px; font-size:0.9rem; color:#9CA3AF;">
                        Remaining CLV: <strong style="color:#FFF;">${info['remaining_clv']:,.0f}</strong><br>
                        Expected Loss: <strong style="color:{tier_colors[tier]};">${info['expected_loss']:,.0f}</strong><br>
                        Avg Churn Prob: <strong style="color:{tier_colors[tier]};">{info['avg_probability']:.1%}</strong>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # ── Charts ────────────────────────────────────────
            st.markdown('<div class="section-header">Visual Analysis</div>', unsafe_allow_html=True)

            tab_gauge, tab_bars, tab_scatter, tab_dist, tab_box, tab_top = st.tabs([
                "📊 Risk Gauge",
                "📈 Tier Revenue",
                "🔵 CLV vs Churn",
                "📉 CLV Distribution",
                "📦 Charges by Risk",
                "🏆 Top At-Risk",
            ])

            with tab_gauge:
                st.plotly_chart(plot_revenue_at_risk_gauge(rev_metrics), use_container_width=True)

            with tab_bars:
                st.plotly_chart(plot_risk_tier_revenue(rev_metrics), use_container_width=True)

            with tab_scatter:
                st.plotly_chart(plot_clv_vs_churn_scatter(clv_df), use_container_width=True)

            with tab_dist:
                st.plotly_chart(plot_clv_distribution(clv_df), use_container_width=True)

            with tab_box:
                st.plotly_chart(plot_monthly_charges_by_risk(clv_df), use_container_width=True)

            with tab_top:
                top_n = st.slider("Number of customers to show", 5, 30, 15, key="clv_topn")
                st.plotly_chart(plot_top_at_risk_customers(clv_df, n=top_n), use_container_width=True)

            # ── Detailed Data Table ───────────────────────────
            st.markdown('<div class="section-header">Customer-Level CLV Data</div>', unsafe_allow_html=True)

            show_cols = [c for c in ["customerID", "MonthlyCharges", "tenure", "TotalCharges",
                                      "HistoricalCLV", "ProjectedCLV", "RemainingCLV",
                                      "ChurnProbability", "RiskTier"] if c in clv_df.columns]
            display_df = clv_df[show_cols].copy()
            display_df["ExpectedLoss"] = clv_df["ChurnProbability"] * clv_df["RemainingCLV"]
            display_df = display_df.sort_values("ExpectedLoss", ascending=False)

            st.dataframe(
                display_df.head(200).style.format({
                    "HistoricalCLV": "${:,.0f}",
                    "ProjectedCLV": "${:,.0f}",
                    "RemainingCLV": "${:,.0f}",
                    "ExpectedLoss": "${:,.0f}",
                    "ChurnProbability": "{:.2%}",
                }),
                use_container_width=True,
                hide_index=True,
            )

            # ── Download ──────────────────────────────────────
            csv = display_df.to_csv(index=False)
            st.download_button(
                "⬇️ Export CLV Report (CSV)",
                csv,
                "churnshield_clv_report.csv",
                "text/csv",
            )
