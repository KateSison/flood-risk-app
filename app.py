import logging

import pandas as pd
import sklearn
import streamlit as st

import predictor as P

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("flood_app")

st.set_page_config(page_title="Barangay Flood Risk Predictor", page_icon="🌊", layout="wide")

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1150px;}
.hero {background: linear-gradient(120deg, #0b4f8a 0%, #1d8fc9 60%, #3bb6c4 100%); color: #fff;
       padding: 26px 30px; border-radius: 16px; margin-bottom: 14px;}
.hero h1 {color: #fff; margin: 0 0 4px 0; font-size: 2rem;}
.hero p {color: #e8f6ff; margin: 0; font-size: 1.02rem;}
.disclaimer {background: rgba(217,154,0,.13); border-left: 5px solid #d99a00; padding: 10px 14px;
             border-radius: 8px; font-size: .9rem; margin-bottom: 14px;}
.section {font-weight: 700; font-size: 1.02rem; margin: 6px 0 2px 0;}
.result {padding: 18px 22px; border-radius: 14px;}
.result .small {font-size: .85rem; opacity: .75; text-transform: uppercase; letter-spacing: .06em;}
.result .level {font-size: 2.6rem; font-weight: 800; line-height: 1.15;}
.result .conf {font-size: 1rem; margin-top: 2px;}
.meter {display: flex; gap: 4px; margin: 14px 0 6px 0;}
.seg {flex: 1; text-align: center; color: #fff; padding: 7px 0; font-size: .82rem; font-weight: 600;
      border-radius: 8px; opacity: .28;}
.seg.on {opacity: 1; box-shadow: 0 0 0 3px rgba(128,128,128,.45);}
.prow {display: flex; align-items: center; gap: 10px; margin: 7px 0;}
.pl {width: 92px; font-size: .92rem;}
.ptrack {flex: 1; height: 16px; background: rgba(128,128,128,.18); border-radius: 8px; overflow: hidden;}
.pfill {height: 100%; border-radius: 8px;}
.pv {width: 52px; text-align: right; font-size: .92rem; font-variant-numeric: tabular-nums;}
.xrow {margin: 10px 0;}
.xhead {display: flex; justify-content: space-between; font-size: .93rem;}
.xsub {font-size: .8rem; opacity: .7;}
.advice {background: rgba(46,158,91,.10); border-radius: 10px; padding: 10px 14px; margin-top: 10px;}
.mcard {background: rgba(128,128,128,.10); border-radius: 12px; padding: 14px 16px; text-align: center;}
.mcard .v {font-size: 1.8rem; font-weight: 800;}
.mcard .l {font-size: .82rem; opacity: .75;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

DISCLAIMER = ("⚠️ <b>Educational use only.</b> This model was trained on <b>synthetic (computer-generated) "
              "data</b>. Predictions are for learning purposes and must <b>not</b> be used for real academic, "
              "agricultural, disaster, financial, or medical decisions.")


@st.cache_resource
def get_artifacts():
    return P.load_artifacts()


try:
    model, meta, ref = get_artifacts()
except Exception:
    log.exception("Model failed to load")
    st.error("Sorry, the prediction model could not be loaded. Please try again later or contact the developers.")
    st.stop()

st.markdown('<div class="hero"><h1>🌊 Barangay Flood Risk Predictor</h1>'
            '<p>Estimate whether a barangay faces <b>Low, Moderate, High or Severe</b> flood risk '
            'from terrain, rainfall, drainage and flood history.</p></div>', unsafe_allow_html=True)
st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
def init_state():
    for col, spec in P.NUMERIC_SPECS.items():
        st.session_state.setdefault(col, float(spec[3]))
    st.session_state.setdefault("past_flood_events_5yr", 1)
    st.session_state.setdefault("drainage_condition", "Fair")
    st.session_state.setdefault("soil_type", "Loam")
    st.session_state.setdefault("high_tide_during_rain", False)
    st.session_state.setdefault("predicted", False)


def apply_preset(name):
    for k, v in P.PRESETS[name].items():
        st.session_state[k] = v
    st.session_state["predicted"] = True


def mark_predicted():
    st.session_state["predicted"] = True


def current_values():
    vals = {c: st.session_state.get(c) for c in P.REQUIRED}
    vals["high_tide_during_rain"] = 1 if st.session_state.get("high_tide_during_rain") else 0
    return vals


def num(col):
    label, lo, hi, _d, step, hlp = P.NUMERIC_SPECS[col]
    st.number_input(label, min_value=float(lo), max_value=float(hi), step=float(step), key=col, help=hlp)


def prob_bars(proba):
    rows = ""
    for lvl, p in zip(P.ORDER, proba):
        c = P.LEVEL_COLORS[lvl]
        rows += (f'<div class="prow"><span class="pl">{lvl}</span><div class="ptrack">'
                 f'<div class="pfill" style="width:{max(float(p) * 100, 0.8):.1f}%;background:{c}"></div></div>'
                 f'<span class="pv">{P.fmt_pct(p)}</span></div>')
    return rows


def simple_bars(pairs, vmax, color, fmt="{:.3f}"):
    rows = ""
    for name, v in pairs:
        w = max(min(v / vmax, 1.0), 0.0) * 100 if vmax else 0
        rows += (f'<div class="prow"><span class="pl" style="width:210px">{name}</span><div class="ptrack">'
                 f'<div class="pfill" style="width:{w:.1f}%;background:{color}"></div></div>'
                 f'<span class="pv">{fmt.format(v)}</span></div>')
    return rows


def show_result(level, proba, X_row):
    idx = P.ORDER.index(level)
    conf = float(max(proba))
    color = P.LEVEL_COLORS[level]
    left, right = st.columns([1, 1])
    with left:
        segs = "".join(
            f'<div class="seg{" on" if i == idx else ""}" style="background:{P.LEVEL_COLORS[l]}">{l}</div>'
            for i, l in enumerate(P.ORDER))
        st.markdown(
            f'<div class="result" style="background:{color}22;border-left:8px solid {color}">'
            f'<div class="small">Predicted flood risk</div>'
            f'<div class="level" style="color:{color}">{level}</div>'
            f'<div class="conf">{P.confidence_word(conf)} · {P.fmt_pct(conf)} probability</div>'
            f'<div class="meter">{segs}</div></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="advice">💡 {P.ADVICE[level]}</div>', unsafe_allow_html=True)
        if conf < 0.5:
            second = sorted(range(4), key=lambda i: -proba[i])[1]
            st.caption(f"Close call: the next most likely level is **{P.ORDER[second]}** ({P.fmt_pct(proba[second])}).")
    with right:
        st.markdown("**How likely is each level?**")
        st.markdown(prob_bars(proba), unsafe_allow_html=True)

    st.markdown("#### Why this prediction?")
    try:
        exp, _ = P.explain(model, X_row, ref)
        html = ""
        for r in exp.itertuples():
            up = r.effect > 0
            arrow = "▲" if up else "▼"
            word = f"pushes toward {level}" if up else f"pulls away from {level}"
            c = color if up else "#8a8f98"
            html += (f'<div class="xrow"><div class="xhead"><span><b>{r.feature}</b>: {P.fmt_value(r.your_value)} '
                     f'<span class="xsub">(typical: {P.fmt_value(r.typical)})</span></span>'
                     f'<span style="color:{c}">{arrow} {word}</span></div>'
                     f'<div class="ptrack"><div class="pfill" style="width:{max(r.share, 1):.0f}%;background:{c}"></div>'
                     f'</div></div>')
        st.markdown(html, unsafe_allow_html=True)
        st.caption("Each bar shows how much of the model's reasoning comes from that factor, compared with a "
                   "typical barangay. Top 5 factors shown.")
    except Exception:
        log.exception("Explanation failed")
        st.caption("An explanation is not available for this input.")


init_state()
tab_pred, tab_batch, tab_about = st.tabs(["🔮 Predict", "📂 Batch (CSV)", "ℹ️ About the Model"])

# ---------------------------------------------------------------- PREDICT
with tab_pred:
    st.markdown("**Try an example:**")
    cols = st.columns(len(P.PRESETS))
    for c, name in zip(cols, P.PRESETS):
        c.button(name, on_click=apply_preset, args=(name,))
    st.caption("…or enter your own values below and press **Predict flood risk**.")

    with st.form("single"):
        a, b, c = st.columns(3)
        with a:
            st.markdown('<div class="section">📍 Location & terrain</div>', unsafe_allow_html=True)
            num("elevation_m")
            num("slope_deg")
            num("dist_to_river_m")
            num("dist_to_coast_m")
        with b:
            st.markdown('<div class="section">🌧️ Weather</div>', unsafe_allow_html=True)
            num("rainfall_24h_mm")
            st.checkbox("High tide during the rain", key="high_tide_during_rain")
            lbl, lo, hi, _d, step, hlp = P.INT_SPECS["past_flood_events_5yr"]
            st.number_input(lbl, min_value=int(lo), max_value=int(hi), step=int(step),
                            key="past_flood_events_5yr", help=hlp)
        with c:
            st.markdown('<div class="section">🏘️ Land & community</div>', unsafe_allow_html=True)
            num("impervious_surface_ratio")
            num("population_density")
            st.selectbox(P.CHOICES["drainage_condition"][0], P.CHOICES["drainage_condition"][1],
                         key="drainage_condition")
            st.selectbox(P.CHOICES["soil_type"][0], P.CHOICES["soil_type"][1], key="soil_type")
        st.form_submit_button("🔍 Predict flood risk", type="primary", on_click=mark_predicted)

    if st.session_state.get("predicted"):
        vals = current_values()
        errors, _ = P.validate_row(vals)
        if errors:
            for e in errors:
                st.error(e)
        else:
            try:
                for w in P.range_warnings(vals, meta):
                    st.warning(w)
                level, proba, X_row = P.predict_one(model, vals)
                st.divider()
                show_result(level, proba, X_row)
            except Exception:
                log.exception("Prediction failed")
                st.error("Something went wrong while making the prediction. "
                         "Please check your inputs and try again.")

# ---------------------------------------------------------------- BATCH
with tab_batch:
    st.markdown("#### Predict many barangays at once")
    st.write("Upload a CSV with these columns (extra columns such as an ID are kept in the results):")
    st.code(", ".join(P.REQUIRED))
    template = pd.DataFrame([{
        "elevation_m": 19.5, "dist_to_river_m": 905, "dist_to_coast_m": 2905, "rainfall_24h_mm": 104,
        "impervious_surface_ratio": 0.39, "population_density": 1885, "slope_deg": 3.5,
        "past_flood_events_5yr": 1, "drainage_condition": "Fair", "soil_type": "Loam",
        "high_tide_during_rain": 0}])
    st.download_button("⬇️ Download CSV template", template.to_csv(index=False), "template.csv", "text/csv")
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
                st.dataframe(out)
                st.bar_chart(out["predicted_risk"].value_counts().reindex(P.ORDER).fillna(0))
                st.download_button("⬇️ Download results", out.to_csv(index=False), "predictions.csv", "text/csv")
        except Exception:
            log.exception("Batch failed")
            st.error("We couldn't read that file. Please upload a valid CSV that follows the template.")

# ---------------------------------------------------------------- ABOUT
with tab_about:
    m = meta["test_metrics"]
    st.markdown("#### Algorithm")
    st.write(f"**Final model: {meta['model_name']}.** It was chosen because it had the highest 5-fold "
             f"cross-validated macro-F1 on the training data among six tuned candidates. Preprocessing "
             f"(scaling, encoding, engineered features) is saved in the same pipeline, so the app applies exactly "
             f"the same transformations used in training.")
    st.markdown("#### Dataset")
    st.write(f"**S3 – Barangay Flood Risk**, a *synthetic* dataset (1,800 barangays × 13 columns) generated by the "
             f"CS 105 instructor in a Western Visayas context. Split: {meta['n_train']} training / "
             f"{meta['n_test']} held-out test barangays (stratified).")

    st.markdown("#### Test-set performance (never used for training or tuning)")
    k1, k2, k3 = st.columns(3)
    for col, val, lab in [(k1, f"{m['accuracy']:.1%}", "Accuracy"), (k2, f"{m['macro_f1']:.3f}", "Macro F1"),
                          (k3, f"{m['macro_roc_auc']:.3f}", "Macro ROC-AUC")]:
        col.markdown(f'<div class="mcard"><div class="v">{val}</div><div class="l">{lab}</div></div>',
                     unsafe_allow_html=True)
    st.write("")
    left, right = st.columns(2)
    with left:
        st.markdown("**Per-class results**")
        pc = pd.DataFrame(m["per_class"]).T.loc[P.ORDER].round(3)
        pc.columns = ["Precision", "Recall", "F1"]
        st.dataframe(pc)
    with right:
        if meta.get("confusion_matrix"):
            st.markdown("**Confusion matrix** (rows = actual, columns = predicted)")
            cmx = pd.DataFrame(meta["confusion_matrix"], index=[f"Actual {l}" for l in P.ORDER],
                               columns=[f"Pred {l}" for l in P.ORDER])
            st.dataframe(cmx)
    st.caption("About 97% of predictions are within one risk level of the true level; the model most often "
               "confuses neighbouring levels.")

    st.markdown("#### Model comparison (5-fold CV macro-F1, training data)")
    cv = sorted(meta["cv_results"].items(), key=lambda kv: -kv[1])
    st.markdown(simple_bars(cv, 1.0, "#1d8fc9"), unsafe_allow_html=True)
    if meta.get("experiments"):
        st.caption("Extra experiments (no class weights, larger C, ordinal logistic, RBF-SVM) all scored within "
                   "about 0.60–0.62 macro-F1, so no change was made to the final model.")

    st.markdown("#### What matters most to the model")
    imp = sorted(((P.NICE.get(k, k), max(v, 0.0)) for k, v in meta["importance"].items()), key=lambda kv: -kv[1])
    st.markdown(simple_bars(imp, max(v for _, v in imp) or 1, "#3bb6c4"), unsafe_allow_html=True)
    st.caption("Permutation importance: drop in macro-F1 when a feature is shuffled.")

    st.markdown("#### Limitations and ethics")
    st.write(
        "- The data is synthetic, so results do not describe real barangays.\n"
        "- Classes overlap, so the model is right about 6 times out of 10; most mistakes are one level off.\n"
        "- The model can look very sure at extreme inputs. That is a property of the method, not proof of safety.\n"
        "- Inputs are not stored and no personal data is collected (Data Privacy Act of 2012, RA 10173).\n"
        "- Misuse risk: treating a prediction as an official hazard map could mislead people. "
        "Always follow official PAGASA, NDRRMC, and local government advisories."
    )
    if meta.get("sklearn_version") and meta["sklearn_version"] != sklearn.__version__:
        st.caption(f"Model trained with scikit-learn {meta['sklearn_version']}; server runs {sklearn.__version__}.")
