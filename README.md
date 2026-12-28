# RISK / LAB — Adaptive Credit Risk Intelligence

An interactive historical credit-risk research prototype built on LendingClub accepted-loan data. It integrates tree-based scoring, temporal model monitoring, explainability, experimental reinforcement learning and modeled maintenance-cost trade-offs.

**Research demonstration only. Not a lending decision system.**

## Highlights

- XGBoost and LightGBM scoring with 14 borrower features and individual tree SHAP contributions.
- Monthly historical policy replay, feature PSI monitoring and delayed-label assumptions.
- Thirteen maintenance policies, including frozen, periodic, PSI-triggered and Dueling Double DQN policies.
- Cost–AUC Pareto analysis and exploratory paired block bootstrap.

## Results and interpretation

The V6 scorer was trained on 29,096 historical observations and evaluated on 282,787 accepted loans issued in 2015. The XGBoost and LightGBM AUCs were approximately 0.6326; Brier scores were approximately 0.1239 and 0.1240. These are separate from the V5.4 mean monthly AUC results.

At modeled update cost λ=0.005, the XGBoost 36-month-lag replay produced mean monthly AUC 0.6323 for Frozen and 0.6392 for Dueling 42. Their modeled costs were 0.0694 and 0.0840, respectively. The higher discrimination did not translate into lower total modeled cost. OOD flags triggered throughout the observed replay; RL superiority is not established.

## Architecture

Historical loan data → chronological filtering and preprocessing → XGB/LGBM scoring → drift and delayed-label monitoring → maintenance policy replay → cost analysis → Streamlit dashboard.

## Run locally

Python 3.12 is recommended. From the repository root:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Aggregate dashboard data are included. To enable scoring, copy trusted `XGB.joblib`, `LGBM.joblib` and `scorer_metrics.csv` from your existing V6 models folder into `models/`, or train locally using a lawfully obtained dataset:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py --data /path/to/accepted_2007_to_2018Q4.csv.gz --jobs 1
```

Never load untrusted joblib files. Use the same package versions as the training environment when loading existing models. Raw loan-level data and trained model binaries are intentionally excluded from this package. See `docs/DEPLOYMENT.md` before publishing.

## Repository layout

- `app.py`: V6.1 dashboard entry point
- `train.py`: historical scoring pipeline
- `data/`: aggregate experiment outputs for dashboard pages
- `research/`: historical experiment scripts, retained as research snapshots
- `models/`: local trained scoring artifacts (not included)
- `docs/`: methodology limitations and deployment instructions

## Limitations

The data contain accepted loans with terminal outcomes, not all applicants. A 36-month label embargo is an assumption, not observed charge-off availability. The 2015 replay has been repeatedly inspected and is exploratory rather than independent validation. The cost function and fixed acceptance ranking are hypothetical, not realized profit or a real approval policy. The RL development history is short, seeds disagree and OOD fallback is frequent. SHAP contributions explain model output, not causal effects. No current-population calibration, fairness validation or production approval is claimed. V4 global explanations and V6 individual explanations refer to different models. The packaged V5.4 replay covers XGBoost with a 36-month lag only.
