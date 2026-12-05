# Barangay Flood Risk Predictor (CS 105 Final Project)

A machine learning web app that predicts a barangay's flood risk level (**Low, Moderate, High or Severe**) from terrain, rainfall, drainage, soil and flood-history features.

**Live app:** _(paste your streamlit.app link here)_

> **Educational use only.** Trained on synthetic data (S3 Barangay Flood Risk, provided by the CS 105 instructor). Not for real academic, agricultural, disaster, financial, or medical decisions.

## What we did

1. **Problem framing:** flood risk as a 4-class ordinal classification task (target: `flood_risk_level`, classes are imbalanced: about 45% Low, 30% Moderate, 17% High, 8% Severe).
2. **Exploratory data analysis:** class balance, distributions, outliers, correlations and risk by category (6 visualizations in the notebook).
3. **Preprocessing and feature engineering (leakage-safe pipeline):** ordinal and one-hot encoding, log transforms for skewed features, three interaction features, scaling, and balanced class weights.
4. **Model comparison:** Decision Tree and Logistic Regression (baselines), kNN, Random Forest, Gradient Boosting, and a Stacking hybrid, compared with 5-fold stratified cross-validation and tuned with grid or randomized search (macro-F1).
5. **Final model:** chosen from cross-validation only. Logistic Regression won; extra experiments (no class weights, larger C, ordinal logistic, RBF-SVM) did not beat it.
6. **Evaluation and interpretability:** one evaluation on a held-out 20% test set, permutation importance, and per-prediction explanations.
7. **Deployment:** saved pipeline (joblib) served through a Streamlit app on Streamlit Community Cloud.

## Results (held-out test set, 360 barangays)

| Metric | Value |
|---|---|
| Accuracy | 63.6% |
| Macro F1 | 0.574 |
| Macro ROC-AUC | 0.861 |
| Predictions within one risk level | about 97% |

Rainfall, elevation, past floods, drainage and distance to river matter most. The classes overlap heavily, which limits accuracy; most errors are one level off.

## App features
- One-click example barangays and a grouped input form with validation (required fields, data types, ranges)
- Result with a risk meter, confidence and the probability of every level
- "Why this result?" panel with the top 5 contributing factors, and a what-if chart for rainfall
- Batch prediction from a CSV file (template included)
- "About the Model" tab: algorithm, dataset, test metrics, confusion matrix, model comparison, feature importance, limitations

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface |
| `predictor.py` | Validation, prediction and explanation logic |
| `features.py` | Feature engineering used by the saved pipeline (must stay with the model) |
| `flood_model.joblib` | Saved preprocessing + model pipeline |
| `model_meta.json` | Metrics, model comparison, feature ranges |
| `reference_sample.csv` | Training sample used for explanations |
| `requirements.txt` | Python dependencies |

The training notebook (`Flood_Risk_ML_Notebook.ipynb`) is submitted with the project documentation.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Use the scikit-learn version recorded in `model_meta.json` (`sklearn_version`) so the saved model loads correctly.

## Data privacy and ethics
No personal data is collected or stored (Data Privacy Act of 2012, RA 10173). The model should not replace official PAGASA, NDRRMC or local government advisories.

## Group members
| Member | Role |
|---|---|
| Kathrina Casandra Sison | Data and preprocessing |
| Kea Joy Langreo | Models and evaluation |
| John Martin Pabriaga | App and deployment |
| Jowelyn Liza | Report |
| Lorie Mae Tupaz | Presentation and submission |
