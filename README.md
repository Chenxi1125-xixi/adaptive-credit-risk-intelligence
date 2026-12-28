# RISK / LAB — Adaptive Credit Risk Intelligence

**An end-to-end credit risk research platform for temporal model monitoring, explainable machine learning, and adaptive model maintenance.**

[![Launch live demo](https://img.shields.io/badge/Live%20Demo-Launch%20Dashboard-176B87?style=for-the-badge)](https://adaptive-credit-risk-intelligence.streamlit.app/)

**[Open the interactive dashboard](https://adaptive-credit-risk-intelligence.streamlit.app/)** · [Source code](https://github.com/Chenxi1125-xixi/adaptive-credit-risk-intelligence)

No local installation is required to explore the hosted demo. Select a workspace from the sidebar, or load an illustrative borrower profile to compare XGBoost and LightGBM predictions.

> Historical research prototype only. Not a live lending decision system.

## Project at a glance

| Historical evaluation loans | Maintenance policies | Dashboard modules | Best mean monthly AUC* |
| :---: | :---: | :---: | :---: |
| 282,787 | 13 | 6 | 0.6392 |

*XGBoost V5.4 exploratory 2015 replay, assumed 36-month label lag, modeled update cost λ = 0.005. This is not the standalone scoring model's pooled AUC.*

## Research objective

Credit risk models may lose relevance as borrower populations and economic conditions change. This project investigates whether temporal retraining, recency weighting, drift-triggered updates and reinforcement learning can improve discrimination while accounting for model maintenance costs and delayed outcomes.

The platform combines historical LendingClub accepted-loan data, chronological model evaluation, explainable tree models, drift monitoring and experimental policy replay in an interactive Streamlit application.

## Interactive dashboard

| Workspace | What to explore |
| --- | --- |
| Executive overview | Monthly AUC, policy comparisons and historical performance |
| Credit risk scoring | Illustrative borrower profiles, XGBoost/LightGBM estimates and individual tree SHAP contributions |
| Data drift monitoring | Feature-level population stability index (PSI) and Jensen–Shannon divergence |
| Model explainability | Global feature importance using mean absolute SHAP contributions |
| RL decision center | Historical Dueling Double DQN policy replay, cumulative reward and out-of-distribution safety fallback |
| Business optimization | Modeled credit loss, update costs, policy comparisons and cost–AUC Pareto trade-offs |

## System architecture

```mermaid
flowchart TD
    A[Historical LendingClub accepted loans] --> B[Chronological filtering and feature preprocessing]
    B --> C[XGBoost and LightGBM scoring]
    B --> D[Historical model bank and delayed-label replay]
    C --> E[Individual and global SHAP analysis]
    D --> F[PSI and JS drift monitoring]
    D --> G[Periodic, drift-triggered and RL maintenance policies]
    F --> G
    G --> H[OOD detection and safety fallback]
    G --> I[Modeled cost and AUC comparison]
    H --> I
    C --> J[Streamlit research dashboard]
    E --> J
    F --> J
    I --> J
```

## Methodology

- **Temporal validation:** chronological cohorts and an assumed label-maturity embargo rather than random train/test splitting for historical replay.
- **Credit scoring:** XGBoost and LightGBM using 14 borrower features, including loan amount, income, FICO, debt-to-income ratio and credit utilization.
- **Drift monitoring:** PSI and Jensen–Shannon divergence to characterize changing feature distributions.
- **Adaptive maintenance:** frozen, periodic, recency-weighted, drift-triggered and experimental Dueling Double DQN strategies.
- **Model governance:** OOD detection, safety fallback, seed-stability analysis and exploratory paired block bootstrap.
- **Business evaluation:** discrimination and hypothetical credit-loss/update-cost trade-offs, rather than AUC alone.

## Experimental results

### Standalone credit scoring (V6)

Training observations: **29,096**. Evaluation observations: **282,787** accepted loans issued in 2015.

| Model | AUC | Brier score |
| --- | ---: | ---: |
| XGBoost | 0.6326 | 0.1239 |
| LightGBM | 0.6326 | 0.1240 |

### Historical maintenance replay (V5.4)

XGBoost, assumed 36-month label lag, update cost λ = 0.005.

| Policy | Mean monthly AUC | Modeled cost |
| --- | ---: | ---: |
| Frozen | 0.6323 | 0.0694 |
| Dueling 42 | 0.6392 | 0.0840 |

The higher mean monthly AUC did not translate into lower modeled cost. The observed replay triggered OOD detection throughout, and the safe RL policy reverted to cost-adaptive PSI. These results do not establish RL superiority; they illustrate why adaptive maintenance must be evaluated jointly on discrimination, cost and robustness.

## Technology stack

**Python · pandas · NumPy · scikit-learn · XGBoost · LightGBM · PyTorch · SHAP / tree contributions · Plotly · Streamlit · Git / GitHub**

## Repository structure

```text
.
├── app.py          # Streamlit dashboard entry point
├── train.py        # Historical scoring pipeline
├── requirements.txt
├── data/           # Aggregate historical experiment outputs
├── models/         # Scoring artifacts and evaluation metrics
├── research/       # Historical experiment scripts
└── README.md
```

## Reproduce locally

Python 3.12 is recommended. From the repository root:

```bash
git clone https://github.com/Chenxi1125-xixi/adaptive-credit-risk-intelligence.git
cd adaptive-credit-risk-intelligence
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

To retrain the scoring models using a lawfully obtained LendingClub dataset:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py --data /path/to/accepted_2007_to_2018Q4.csv.gz --jobs 1
```

Raw loan-level data are not included. Only load trusted model artifacts and use package versions compatible with the training environment. Historical research scripts are retained as experiment snapshots; they are not all required to run the dashboard.

## Limitations and responsible use

- The dataset contains accepted loans with terminal outcomes, not all applicants; it is subject to selection and outcome-availability limitations.
- The 36-month label embargo is an assumption, not observed charge-off availability. The 2015 replay was repeatedly inspected and is exploratory, not independent validation.
- Costs and fixed acceptance ranking are hypothetical, not realized profit or an actual approval policy.
- RL development history is limited, seeds disagree, and OOD fallback was triggered throughout the observed replay.
- SHAP explains model outputs, not causal effects. V4 global explanations and V6 individual explanations refer to different models.
- No current-population calibration, fairness validation or production approval is claimed. The packaged V5.4 replay covers XGBoost with a 36-month lag only.

## Author

Chenxi Liu — Graduate research portfolio in statistical learning, data science and financial risk modeling.
