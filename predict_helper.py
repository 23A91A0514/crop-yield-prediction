import sys
import os
from pathlib import Path
import json
import joblib
import pandas as pd

from climate_advisor import (
    compute_weather_medians,
    find_best_yield_conditions,
    resolve_weather_context,
    simulate_what_if,
)

# Compatibility patch for unpickling gradient boosting across sklearn versions
try:
    import sklearn._loss._loss
    sys.modules['_loss'] = sklearn._loss._loss
except (ImportError, AttributeError):
    pass

ROOT = Path(__file__).resolve().parent
META = json.loads((ROOT / "metadata.json").read_text(encoding="utf-8"))

# Load best model
best_model_rel = META.get("best_model_path", "models/random_forest.joblib")
MODEL = joblib.load(ROOT / best_model_rel)

# Load weather lookup table
WEATHER_FILE = ROOT / "state_year_weather_lookup.csv"
if WEATHER_FILE.exists():
    WEATHER = pd.read_csv(WEATHER_FILE)
    WEATHER["State_Name"] = WEATHER["State_Name"].astype(str).str.strip().str.title()
    WEATHER["Crop_Year"] = pd.to_numeric(WEATHER["Crop_Year"], errors="coerce")
else:
    WEATHER = pd.DataFrame(columns=["State_Name", "Crop_Year"] + META.get("weather_features", []))

GLOBAL_WEATHER_MEDIANS, STATE_WEATHER_MEDIANS = compute_weather_medians(
    WEATHER, META.get("weather_features", [])
)


def get_weather_features(state, year):
    """
    Retrieve weather features for a given state and year from the lookup table.
    Returns (weather_dict, is_matched).
    """
    state_norm = str(state).strip().title()
    year_norm = int(year)
    match = WEATHER[
        (WEATHER["State_Name"] == state_norm) &
        (WEATHER["Crop_Year"] == year_norm)
    ]
    weather_dict = {}
    is_matched = not match.empty
    for col in META["weather_features"]:
        val = match.iloc[0][col] if is_matched and pd.notna(match.iloc[0][col]) else float("nan")
        weather_dict[col] = float(val)
    return weather_dict, is_matched


def build_feature_dataframe(state, crop, season, year, area):
    """
    Build the full feature DataFrame expected by the trained pipeline models,
    automatically looking up weather features.
    """
    state_norm = str(state).strip().title()
    crop_norm = str(crop).strip().title()
    season_norm = str(season).strip().title()
    year_norm = int(year)
    area_val = float(area)

    weather_dict, is_matched = get_weather_features(state_norm, year_norm)

    row = {
        "State_Name": state_norm,
        "Crop": crop_norm,
        "Season": season_norm,
        "Crop_Year": year_norm,
        "Area": area_val,
        **weather_dict
    }
    X = pd.DataFrame([row], columns=META["feature_columns"])
    return X, is_matched, weather_dict


def predict_yield(state, crop, season, year, area):
    """
    Predict crop yield (tonnes/ha) using the best trained model.
    Automatically fetches weather features based on state and year.
    """
    X, _, _ = build_feature_dataframe(state, crop, season, year, area)
    return float(MODEL.predict(X)[0])


def simulate_climate_scenario(state, crop, season, year, area, delta_temp_c=0.0, delta_rain_pct=0.0):
    """Run Climate What-If yield simulation for temperature (°C) and rainfall (%) changes."""
    state_norm = str(state).strip().title()
    _, sim_weather, _, _ = resolve_weather_context(
        WEATHER, META["weather_features"], state_norm, year, GLOBAL_WEATHER_MEDIANS, STATE_WEATHER_MEDIANS
    )
    base_row = {
        "State_Name": state_norm,
        "Crop": str(crop).strip().title(),
        "Season": str(season).strip().title(),
        "Crop_Year": int(year),
        "Area": float(area),
    }
    model_label = str(META.get("best_model", "xgboost")).replace("_", " ").title()
    return simulate_what_if(
        {model_label: MODEL},
        model_label,
        base_row,
        sim_weather,
        META["feature_columns"],
        delta_temp_c=delta_temp_c,
        delta_rain_pct=delta_rain_pct,
    )


def get_best_yield_conditions(state, crop, season, year, area):
    """Find optimal climate (ML-searched) and soil (agronomic reference) conditions for peak yield."""
    state_norm = str(state).strip().title()
    _, sim_weather, _, _ = resolve_weather_context(
        WEATHER, META["weather_features"], state_norm, year, GLOBAL_WEATHER_MEDIANS, STATE_WEATHER_MEDIANS
    )
    base_row = {
        "State_Name": state_norm,
        "Crop": str(crop).strip().title(),
        "Season": str(season).strip().title(),
        "Crop_Year": int(year),
        "Area": float(area),
    }
    return find_best_yield_conditions(
        MODEL,
        base_row,
        sim_weather,
        META["feature_columns"],
        META.get("seasons", []),
    )
