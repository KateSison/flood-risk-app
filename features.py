
import numpy as np
import pandas as pd

DRAINAGE_MAP = {"Poor": 0, "Fair": 1, "Good": 2}

def add_features(X):
    X = X.copy()
    X["drainage_score"] = X["drainage_condition"].map(DRAINAGE_MAP)
    X["log_dist_river"] = np.log1p(X["dist_to_river_m"])
    X["log_dist_coast"] = np.log1p(X["dist_to_coast_m"])
    X["log_pop_density"] = np.log1p(X["population_density"])
    X["rain_x_impervious"] = X["rainfall_24h_mm"] * X["impervious_surface_ratio"]
    X["rain_over_elev"] = X["rainfall_24h_mm"] / (X["elevation_m"] + 1)
    X["tide_x_coast"] = X["high_tide_during_rain"] / (1 + X["dist_to_coast_m"] / 1000)
    return X

NUMERIC_COLS = [
    "elevation_m", "log_dist_river", "log_dist_coast", "rainfall_24h_mm",
    "impervious_surface_ratio", "log_pop_density", "slope_deg",
    "high_tide_during_rain", "past_flood_events_5yr", "drainage_score",
    "rain_x_impervious", "rain_over_elev", "tide_x_coast",
]
CATEGORICAL_COLS = ["soil_type"]
