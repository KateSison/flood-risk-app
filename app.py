import logging

import pandas as pd
import sklearn
import streamlit as st

import predictor as P

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("flood_app")

st.set_page_config(page_title="Barangay Flood Risk Predictor", page_icon="🌊", layout="wide")

DISCLAIMER = (
    "⚠️ **Educational use only.** This model was trained on **synthetic (computer-generated) data**. "
    "Its predictions are for learning purposes and must **not** be used for real academic, agricultural, "
    "disaster, financial, or medical decisions."
)


@st.cache_resource
def get_artifacts():
    return P.load_artifacts()


try:
    model, meta, ref = get_artifacts()
except Exception:
    log.exception("Model failed to load")
    st.error("Sorry, the prediction model could not be loaded. Please try again later or contact the developers.")
    st.stop()

page = st.sidebar.radio("Menu", ["🔮 Predict", "📂 Batch (CSV)", "ℹ️ About the Model"])
st.sidebar.info(DISCLAIMER)

LEVEL_STYLE = {"Low": st.success, "Moderate": st.info, "High": st.warning, "Severe": st.error}


def show_result(level, proba, X_row):
    conf = float(max(proba))
    LEVEL_STYLE[level](f"### Predicted flood risk: **{level}**\n\nConfidence: **{conf:.0%}**")
    st.write(P.ADVICE[level])
    order = sorted(range(4), key=lambda i: -proba[i])
    if conf < 0.5:
        st.caption(f"The model is not very sure. The second most likely level is **{P.ORDER[order[1]]}** "
                   f"({proba[order[1]]:.0%}).")
    st.subheader("How likely is each level?")
    st.bar_chart(pd.Series({lvl: float(p) for lvl, p in zip(P.ORDER, proba)}), horizontal=True)

    st.subheader("Why this prediction? (top contributing factors)")
    try:
        exp, _ = P.explain(model, X_row, ref)
        for r in exp.itertuples():
            direction = "pushes toward" if r.effect > 0 else "pulls away from"
            st.write(f"- **{r.feature}** (your value: {r.your_value}) {direction} **{level}** "
                     f"({abs(r.effect) * 100:.0f} percentage points)")
        st.caption("Each factor is compared with a typical barangay; larger numbers mean a bigger influence.")
    except Exception:
        log.exception("Explanation failed")
        st.caption("An explanation is not available for this input.")


if page == "🔮 Predict":
    st.title("🌊 Barangay Flood Risk Predictor")
    st.write("Enter the details of a barangay to estimate its flood risk level "
             "(**Low, Moderate, High or Severe**).")
    st.warning(DISCLAIMER)

    with st.form("single"):
        c1, c2, c3 = st.columns(3)
        vals = {}
        num_cols = list(P.NUMERIC_SPECS.items())
        for i, (col, (label, lo, hi, default, step, hlp)) in enumerate(num_cols):
            with [c1, c2, c3][i % 3]:
                vals[col] = st.number_input(label, min_value=float(lo), max_value=float(hi),
                                            value=float(default), step=float(step), help=hlp)
        with c1:
            lbl, lo, hi, d, step, hlp = P.INT_SPECS["past_flood_events_5yr"]
            vals["past_flood_events_5yr"] = st.number_input(lbl, min_value=int(lo), max_value=int(hi),
                                                            value=int(d), step=int(step), help=hlp)
        with c2:
            lbl, opts, d = P.CHOICES["drainage_condition"]
            vals["drainage_condition"] = st.selectbox(lbl, opts, index=d)
        with c3:
            lbl, opts, d = P.CHOICES["soil_type"]
            vals["soil_type"] = st.selectbox(lbl, opts, index=d)
        with c1:
            vals["high_tide_during_rain"] = 1 if st.checkbox("High tide during the rain") else 0
        submitted = st.form_submit_button("Predict flood risk", type="primary")

    if submitted:
        errors, _ = P.validate_row(vals)
        if errors:
            for e in errors:
                st.error(e)
        else:
            try:
                for w in P.range_warnings(vals, meta):
                    st.warning(w)
                level, proba, X_row = P.predict_one(model, vals)
                show_result(level, proba, X_row)
            except Exception:
                log.exception("Prediction failed")
                st.error("Something went wrong while making the prediction. "
                         "Please check your inputs and try again.")

elif page == "📂 Batch (CSV)":
    st.title("📂 Batch prediction")
    st.warning(DISCLAIMER)
    st.write("Upload a CSV with these columns (an ID column is allowed and will be kept):")
    st.code(", ".join(P.REQUIRED))
    template = pd.DataFrame([{
        "elevation_m": 19.5, "dist_to_river_m": 905, "dist_to_coast_m": 2905, "rainfall_24h_mm": 104,
        "impervious_surface_ratio": 0.39, "population_density": 1885, "slope_deg": 3.5,
        "past_flood_events_5yr": 1, "drainage_condition": "Fair", "soil_type": "Loam",
        "high_tide_during_rain": 0}])
    st.download_button("Download CSV template", template.to_csv(index=False), "template.csv", "text/csv")
    up = st.file_uploader("Upload your CSV", type=["csv"])
    if up is not None:
        try:
            raw = pd.read_csv(up)
            clean, problems = P.validate_batch(raw)
            for p in problems:
                st.warning(p)
            if clean is None:
                st.error("Please fix the file and upload it again.")
            elif len(clean) == 0:
                st.error("No valid rows to predict.")
            else:
                proba = model.predict_proba(clean)
                out = raw.loc[clean.index].copy()
                out["predicted_risk"] = [P.ORDER[i] for i in proba.argmax(axis=1)]
                out["confidence"] = proba.max(axis=1).round(3)
                st.success(f"Predicted {len(out)} barangay(s).")
                st.dataframe(out, use_container_width=True)
                st.bar_chart(out["predicted_risk"].value_counts().reindex(P.ORDER).fillna(0))
                st.download_button("Download results", out.to_csv(index=False), "predictions.csv", "text/csv")
        except Exception:
            log.exception("Batch failed")
            st.error("We couldn't read that file. Please upload a valid CSV that follows the template.")

else:
    st.title("ℹ️ About the Model")
    st.warning(DISCLAIMER)
    m = meta["test_metrics"]
    if meta.get("sklearn_version") and meta["sklearn_version"] != sklearn.__version__:
        st.caption(f"Note: model trained with scikit-learn {meta['sklearn_version']}; "
                   f"this server runs {sklearn.__version__}.")
    st.subheader("Algorithm")
    st.write(f"**Final model:** {meta['model_name']}, chosen because it had the highest 5-fold "
             f"cross-validated macro-F1 on the training data among six tuned candidates "
             f"(Decision Tree, Logistic Regression, kNN, Random Forest, Gradient Boosting, Stacking hybrid).")
    st.write("Preprocessing (scaling, encoding, engineered features) is saved inside the same pipeline "
             "so the app applies exactly the same transformations used in training.")

    st.subheader("Dataset")
    st.write("**S3 – Barangay Flood Risk**, a *synthetic* dataset (1,800 barangays × 13 columns) generated by the "
             "CS 105 instructor with a Western Visayas context. "
             f"Split: {meta['n_train']} training / {meta['n_test']} held-out test barangays (stratified).")

    st.subheader("Test-set performance (never used for training or tuning)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{m['accuracy']:.1%}")
    c2.metric("Macro F1", f"{m['macro_f1']:.3f}")
    c3.metric("Macro ROC-AUC", f"{m['macro_roc_auc']:.3f}")
    pc = pd.DataFrame(m["per_class"]).T.loc[P.ORDER].round(3)
    pc.columns = ["Precision", "Recall", "F1"]
    st.dataframe(pc, use_container_width=True)

    st.subheader("Model comparison (5-fold CV macro-F1)")
    cv = pd.Series(meta["cv_results"]).sort_values()
    st.bar_chart(cv, horizontal=True)

    st.subheader("What matters most to the model")
    imp = pd.Series({P.NICE.get(k, k): v for k, v in meta["importance"].items()}).sort_values()
    st.bar_chart(imp, horizontal=True)
    st.caption("Permutation importance: drop in macro-F1 when a feature is shuffled.")

    st.subheader("Limitations and ethics")
    st.write(
        "- The data is synthetic, so results do not describe real barangays.\n"
        "- Classes overlap, so the model is right about 6 times out of 10; most mistakes are one level off.\n"
        "- Inputs are not stored. No personal data is collected (Data Privacy Act of 2012, RA 10173).\n"
        "- Misuse risk: treating a prediction as an official hazard map could mislead people. "
        "Always follow official PAGASA, NDRRMC, and local government advisories."
    )
