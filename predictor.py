"""Core logic for the Flood Risk app: loading, validation, prediction, explanation.
Kept separate from the UI (app.py) so it can be tested without Streamlit."""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
if BASE not in sys.path:
    sys.path.insert(0, BASE)
import features  # noqa: F401  (needed so joblib can unpickle add_features)

ORDER = ["Low", "Moderate", "High", "Severe"]

# column -> (label, min, max, default, step, help)
NUMERIC_SPECS = {
    "elevation_m": ("Elevation (m above sea level)", 0.0, 200.0, 19.5, 0.5,
                    "Lower areas flood more easily."),
    "dist_to_river_m": ("Distance to nearest river (m)", 0.0, 10000.0, 905.0, 10.0,
                        "Straight-line distance."),
    "dist_to_coast_m": ("Distance to coast (m)", 0.0, 30000.0, 2905.0, 50.0,
                        "Straight-line distance to the shoreline."),
    "rainfall_24h_mm": ("Rainfall in 24 hours (mm)", 0.0, 600.0, 104.0, 1.0,
                        "Forecast or recorded rainfall over one day."),
    "impervious_surface_ratio": ("Impervious surface ratio (0–1)", 0.0, 1.0, 0.39, 0.01,
                                 "Share of land covered by concrete/roofs (0 = none, 1 = all)."),
    "population_density": ("Population density (people/km²)", 0.0, 50000.0, 1885.0, 50.0,
                           "People per square kilometer."),
    "slope_deg": ("Slope (degrees)", 0.0, 45.0, 3.5, 0.1, "Flatter land holds water longer."),
}
INT_SPECS = {
    "past_flood_events_5yr": ("Floods in the past 5 years (count)", 0, 15, 1, 1,
                              "Number of flood events recorded in the last five years."),
}
CHOICES = {
    "drainage_condition": ("Drainage condition", ["Poor", "Fair", "Good"], 1),
    "soil_type": ("Soil type", ["Clay", "Loam", "Sandy"], 1),
    "high_tide_during_rain": ("High tide during the rain?", [0, 1], 0),
}
REQUIRED = list(NUMERIC_SPECS) + list(INT_SPECS) + list(CHOICES)

NICE = {
    "elevation_m": "Elevation", "dist_to_river_m": "Distance to river", "dist_to_coast_m": "Distance to coast",
    "rainfall_24h_mm": "24-hour rainfall", "drainage_condition": "Drainage condition",
    "impervious_surface_ratio": "Impervious surface", "soil_type": "Soil type",
    "population_density": "Population density", "slope_deg": "Slope",
    "high_tide_during_rain": "High tide during rain", "past_flood_events_5yr": "Past floods (5 yrs)",
}

ADVICE = {
    "Low": "Flooding is unlikely under these conditions. Keep monitoring weather updates.",
    "Moderate": "Some flooding is possible. Barangay officials should monitor low-lying areas and drainage.",
    "High": "Flooding is likely. Preparedness steps (clearing drains, alerting residents) would be wise.",
    "Severe": "Serious flooding is likely. This is the highest risk class in this model.",
}


def load_artifacts():
    model = joblib.load(os.path.join(BASE, "flood_model.joblib"))
    with open(os.path.join(BASE, "model_meta.json")) as fh:
        meta = json.load(fh)
    ref = pd.read_csv(os.path.join(BASE, "reference_sample.csv"))
    return model, meta, ref


def validate_row(values):
    """Return (errors, warnings) for one dict of inputs."""
    errors, warnings = [], []
    for col in REQUIRED:
        v = values.get(col)
        if v is None or (isinstance(v, float) and np.isnan(v)) or v == "":
            errors.append(f"'{NICE[col]}' is required.")
    if errors:
        return errors, warnings
    for col, (label, lo, hi, *_rest) in {**NUMERIC_SPECS, **INT_SPECS}.items():
        try:
            v = float(values[col])
        except (TypeError, ValueError):
            errors.append(f"'{label}' must be a number.")
            continue
        if not (lo <= v <= hi):
            errors.append(f"'{label}' must be between {lo:g} and {hi:g} (you entered {v:g}).")
    for col, (label, opts, _d) in CHOICES.items():
        if values[col] not in opts:
            errors.append(f"'{label}' must be one of {opts}.")
    return errors, warnings


def range_warnings(values, meta):
    """Warn when inputs are outside what the model saw in training."""
    out = []
    for col, (lo, hi, _med) in meta.get("feature_ranges", {}).items():
        if col in values and values[col] is not None:
            try:
                v = float(values[col])
            except (TypeError, ValueError):
                continue
            if v < lo or v > hi:
                out.append(f"{NICE.get(col, col)} ({v:g}) is outside the range seen in training "
                           f"({lo:g}–{hi:g}), so the prediction may be less reliable.")
    return out


def to_frame(values):
    row = {c: values[c] for c in REQUIRED}
    row["high_tide_during_rain"] = int(row["high_tide_during_rain"])
    row["past_flood_events_5yr"] = int(row["past_flood_events_5yr"])
    return pd.DataFrame([row])


def predict_one(model, values):
    X = to_frame(values)
    proba = model.predict_proba(X)[0]
    idx = int(np.argmax(proba))
    return ORDER[idx], proba, X


def _logit(p):
    p = min(max(float(p), 1e-4), 1 - 1e-4)
    return float(np.log(p / (1 - p)))


def explain(model, X_row, ref, top_k=5):
    """Occlusion explanation on the log-odds scale. Each feature is replaced by a typical value
    (median / most common) and we see how much the log-odds of the predicted level drops.
    effect > 0 means the feature pushes toward the predicted level. 'share' is the feature's
    portion (%) of the total influence, so it stays meaningful even when the model is very sure."""
    base = model.predict_proba(X_row)[0]
    pred = int(np.argmax(base))
    rows = []
    for col in X_row.columns:
        alt = X_row.copy()
        if pd.api.types.is_numeric_dtype(ref[col]):
            typical = float(ref[col].median())
        else:
            typical = ref[col].mode().iloc[0]
        alt[col] = typical
        effect = _logit(base[pred]) - _logit(model.predict_proba(alt)[0][pred])
        rows.append({"column": col, "feature": NICE.get(col, col), "your_value": X_row[col].iloc[0],
                     "typical": typical, "effect": effect})
    df = pd.DataFrame(rows)
    total = df["effect"].abs().sum()
    df["share"] = (df["effect"].abs() / total * 100) if total > 0 else 0.0
    df = df.reindex(df["effect"].abs().sort_values(ascending=False).index).head(top_k)
    return df.reset_index(drop=True), ORDER[pred]


LEVEL_COLORS = {"Low": "#2e9e5b", "Moderate": "#d99a00", "High": "#ec6a1f", "Severe": "#c62828"}

PRESETS = {
    "Safe hillside": dict(elevation_m=60.0, dist_to_river_m=3000.0, dist_to_coast_m=8000.0,
                            rainfall_24h_mm=40.0, impervious_surface_ratio=0.20, population_density=800.0,
                            slope_deg=12.0, past_flood_events_5yr=0, drainage_condition="Good",
                            soil_type="Sandy", high_tide_during_rain=False),
    "Moderately exposed": dict(elevation_m=14.0, dist_to_river_m=600.0, dist_to_coast_m=2905.0,
                                 rainfall_24h_mm=120.0, impervious_surface_ratio=0.39, population_density=1885.0,
                                 slope_deg=3.5, past_flood_events_5yr=1, drainage_condition="Fair",
                                 soil_type="Loam", high_tide_during_rain=False),
    "Low-lying near river": dict(elevation_m=8.0, dist_to_river_m=250.0, dist_to_coast_m=3000.0,
                                   rainfall_24h_mm=150.0, impervious_surface_ratio=0.50, population_density=3500.0,
                                   slope_deg=1.5, past_flood_events_5yr=2, drainage_condition="Fair",
                                   soil_type="Loam", high_tide_during_rain=False),
    "Typhoon + high tide": dict(elevation_m=3.0, dist_to_river_m=100.0, dist_to_coast_m=500.0,
                                  rainfall_24h_mm=320.0, impervious_surface_ratio=0.60, population_density=6000.0,
                                  slope_deg=0.8, past_flood_events_5yr=4, drainage_condition="Poor",
                                  soil_type="Clay", high_tide_during_rain=True),
}


def rainfall_curve(model, values, lo=0, hi=400, n=21):
    """Predicted probability of each level as rainfall varies, other inputs fixed."""
    X = pd.concat([to_frame(values)] * n, ignore_index=True)
    X["rainfall_24h_mm"] = np.linspace(lo, hi, n)
    proba = model.predict_proba(X)
    out = pd.DataFrame(proba, columns=ORDER)
    out.index = [int(r) for r in X["rainfall_24h_mm"]]
    out.index.name = "Rainfall (mm)"
    return out


def fmt_pct(p):
    p = float(p)
    if p >= 0.995:
        return ">99%"
    if p < 0.005:
        return "<1%"
    return f"{p:.0%}"


def confidence_word(p):
    p = float(p)
    if p >= 0.85:
        return "Very confident"
    if p >= 0.65:
        return "Fairly confident"
    if p >= 0.45:
        return "Moderately sure"
    return "Uncertain (close call)"


def fmt_value(v):
    if isinstance(v, str):
        return v
    try:
        return f"{float(v):,.2f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return str(v)


def validate_batch(df):
    """Return (clean_df, problems) for an uploaded CSV."""
    problems = []
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return None, [f"Missing columns: {', '.join(missing)}"]
    d = df[REQUIRED].copy()
    num_specs = {**NUMERIC_SPECS, **INT_SPECS}
    for col in num_specs:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d["high_tide_during_rain"] = pd.to_numeric(d["high_tide_during_rain"], errors="coerce")
    bad = d.isna().any(axis=1)
    for col, (_label, lo, hi, *_r) in num_specs.items():
        bad |= (d[col] < lo) | (d[col] > hi)
    for col in ("drainage_condition", "soil_type"):
        bad |= ~d[col].isin(CHOICES[col][1])
    bad |= ~d["high_tide_during_rain"].isin([0, 1])
    n_bad = int(bad.sum())
    if n_bad:
        problems.append(f"{n_bad} row(s) had missing, non-numeric, or out-of-range values and were skipped.")
    clean = d[~bad].copy()
    clean["high_tide_during_rain"] = clean["high_tide_during_rain"].astype(int)
    clean["past_flood_events_5yr"] = clean["past_flood_events_5yr"].astype(int)
    return clean, problems
