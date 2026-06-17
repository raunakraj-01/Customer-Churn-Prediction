# 🛡️ ChurnShield AI — Customer Churn Prediction System
**RV College of Engineering | AI Experiential Learning Project 2026**

---

## Project Structure
```
AI EL/
├── app.py                  # Streamlit dashboard (main entry point)
├── requirements.txt        # Python dependencies
├── run.sh                  # One-click launch script
├── src/
│   ├── data_loader.py      # CSV/Excel/IBM Telco ingestion
│   ├── preprocessor.py     # Imputation, encoding, scaling, SMOTE
│   ├── eda.py              # Plotly EDA charts
│   ├── trainer.py          # LR, RF, XGBoost + GridSearchCV
│   ├── evaluator.py        # Metrics, ROC, PR curves, learning curves
│   ├── predictor.py        # Single & batch inference + risk tiers
│   ├── clv.py              # CLV estimation & revenue impact charts
│   ├── feature_engineer.py # Automated feature engineering recipes
│   ├── stats_tests.py      # Chi-Square, t-test, Mann-Whitney U
│   └── fairness.py         # Responsible AI: fairness metrics & bias analysis
├── data/
│   └── raw/                # Downloaded or uploaded datasets
├── models/saved/           # Joblib model artifacts (.pkl)
└── outputs/
    └── predictions/        # Exported CSV predictions
```

---

## System Architecture

```mermaid
flowchart LR
    A["📥 Data Ingestion\n(CSV/Excel/IBM Telco)"] --> B["🧹 Preprocessing\n(Impute → Encode → Scale → SMOTE)"]
    B --> C["🛠️ Feature Engineering\n(8 derived features)"]
    C --> D["🤖 Model Training\n(LR + RF + XGBoost\nGridSearchCV)"]
    D --> E["📈 Evaluation\n(ROC, PR, Learning Curves\nAcceptance Criteria)"]
    E --> F["🔮 Prediction\n(Batch + Single\nRisk Tiers)"]
    F --> H["⚖️ Responsible AI\n(Fairness, Bias, Ethics)"]
    F --> I["💰 Revenue Impact\n(CLV, Revenue at Risk)"]

    subgraph " "
        direction TB
        J["🧪 Statistical Tests\n(Chi², t-test, Mann-Whitney)"] --> C
        K["📊 EDA\n(Distributions, Correlations)"] --> C
    end
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch dashboard
streamlit run app.py

# Or use the script:
bash run.sh
```

---

## Features

| Page | What it does |
|------|-------------|
| 📥 Data Ingestion | Upload CSV/Excel or auto-load IBM Telco dataset |
| 📊 EDA | Distribution, histograms, correlation heatmap, box plots |
| 🧪 Statistical Tests | Chi-Square, t-test, Mann-Whitney U, effect sizes (Cramér's V, Cohen's d) |
| 🛠️ Feature Engineering | Create derived features: AvgMonthlySpend, TenureBin, ContractRiskScore, etc. |
| 🤖 Model Training | Train LR + RF + XGBoost with optional SMOTE & tuning |
| 📈 Evaluation | Metrics table, radar chart, ROC/PR curves, learning curves, acceptance criteria validation |
| 🔮 Predictions | Batch CSV predictions + single customer risk scorer |
| ⚖️ Responsible AI | Fairness metrics, disparate impact, equalized odds, ethics documentation, model card |
| 💰 Revenue Impact | CLV estimation, revenue at risk, top at-risk customers |

---

## Algorithm Selection Justification

We selected three complementary algorithms for this classification task, each serving a distinct purpose:

| Algorithm | Why Selected | Strengths | Trade-offs |
|-----------|-------------|-----------|------------|
| **Logistic Regression** | Interpretable baseline model | Fast, probabilistic output, coefficients are directly interpretable, works well with linearly separable features | Cannot capture complex non-linear relationships |
| **Random Forest** | Non-linear ensemble model | Handles non-linear interactions, built-in feature importance, robust to overfitting due to bagging | Less interpretable than LR, slower to train |
| **XGBoost** | State-of-the-art gradient boosting | Consistently top performer on tabular data, handles missing values, regularization prevents overfitting | Most complex/least interpretable, requires tuning |

**Why not other algorithms?**
- **SVM:** Computationally expensive on large datasets, does not provide native probability estimates, and offers no feature importance.
- **KNN:** Suffers from the curse of dimensionality with many features and does not generalize well to unseen data patterns.
- **Neural Networks:** Overkill for structured/tabular data of this size (~7,000 rows). Tree-based methods consistently outperform deep learning on tabular tasks (see [Grinsztajn et al., 2022](https://arxiv.org/abs/2207.08815)). Neural networks also lack interpretability, which is critical for responsible deployment.

**AI Paradigm Mapping:** This problem is mapped to **Binary Classification** — predicting a categorical outcome (Churn: Yes/No) from customer features. The models output both a class label and a continuous probability score, enabling risk-tier segmentation (High/Medium/Low).

---

## Acceptance Criteria (from PRD)

| Metric | Target |
|--------|--------|
| Accuracy | ≥ 70% |
| Recall | ≥ 75% |
| ROC-AUC | ≥ 0.80 |
| F1 Score | ≥ 0.60 |

These targets are validated automatically on the **Evaluation** page after model training, with pass/fail indicators for each criterion.

---

## Responsible AI & Ethics

### Bias Awareness & Mitigation
- **Class Imbalance:** Addressed using SMOTE (Synthetic Minority Oversampling) to ensure the model does not disproportionately ignore minority classes.
- **Demographic Monitoring:** The ⚖️ Responsible AI dashboard computes fairness metrics (Disparate Impact Ratio, Equalized Odds, False Positive Rate parity) across sensitive attributes like Gender and SeniorCitizen.

### Privacy & Data Protection
- Customer IDs are dropped before model training — no PII is used as a feature.
- Data is processed in-session only and is not stored persistently.

### Human Oversight & Deployment Guidelines
- All predictions are **decision-support tools** — retention actions should be reviewed by customer success managers before execution.
- The model should be **retrained quarterly** (or upon detection of data drift) to maintain accuracy.
- Prediction distributions should be monitored over time to detect concept drift or emerging biases.

### Limitations
- False positives may lead to unnecessary interventions on loyal customers.
- The model learns from historical data which may encode existing biases in business practices.
- Performance may degrade on populations significantly different from the training data.

---

## Tech Stack
`Pandas` · `Scikit-learn` · `XGBoost` · `imbalanced-learn` · `Plotly` · `Streamlit` · `Joblib` · `SciPy`
