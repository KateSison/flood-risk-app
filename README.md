# 🌊 Barangay Flood Risk Predictor (CS 105 Final Project)

Predicts a barangay's flood risk level (**Low / Moderate / High / Severe**) from terrain, rainfall,
drainage, soil and flood-history features. Built with scikit-learn and Streamlit.

> ⚠️ **Educational use only.** Trained on synthetic data (S3 Barangay Flood Risk, CS 105 instructor).
> Not for real academic, agricultural, disaster, financial, or medical decisions.

## Features
- One-click example barangays (Low / Moderate / High / Severe) and a grouped input form with validation (required fields, data types, ranges)
- Plain-language result with a risk meter, confidence wording and probability for every level
- "Why this prediction?" panel: top 5 contributing factors compared with a typical barangay
- Batch prediction from a CSV file (with template)
- "About the Model" page: algorithm, dataset, test metrics, confusion matrix, model comparison, feature importance, limitations

**Live app:** _(paste your streamlit.app link here)_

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

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Use the scikit-learn version recorded in `model_meta.json` (`sklearn_version`) so the saved model loads correctly.

## Model
See the Colab notebook `Flood_Risk_ML_Notebook.ipynb` for EDA, preprocessing, six-model comparison with
5-fold CV, tuning, test evaluation and interpretability.

## Group members
_(add names here)_

## Data privacy
No personal data is collected or stored (Data Privacy Act of 2012, RA 10173).
