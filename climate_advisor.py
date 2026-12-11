"""Climate What-If simulation and Best-Yield Conditions optimization utilities."""

import math
import numpy as np
import pandas as pd

from soil_profiles import get_soil_profile

TEMP_COLUMNS = [
    "temp_avg_maximum_temperature",
    "temp_avg_minimum_temperature",
    "temp_high_maximum_temperature",
    "temp_high_minimum_temperature",
    "temp_low_maximum_temperature",
    "temp_low_minimum_temperature",
]

RAINFALL_POSITIVE_COLUMNS = [
    "rainfall_actual_year_sum",
    "rainfall_actual_monthly_mean",
    "rainfall_normal_year_sum",
    "rainfall_observation_count",
]


def _safe_float(val):
    try:
        f = float(val)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def compute_weather_medians(weather_df, weather_features):
    """Precompute global and per-state fallback medians from historical weather data."""
    global_medians = {}
    state_medians = {}

    if weather_df.empty:
        return global_medians, state_medians

    for col in weather_features:
        if col not in weather_df.columns:
            continue
        series = pd.to_numeric(weather_df[col], errors="coerce")
        if col in TEMP_COLUMNS or col in ("rainfall_normal_year_sum", "rainfall_observation_count"):
            valid = series[series > 0]
        else:
            valid = series.dropna()
        global_medians[col] = float(valid.median()) if not valid.empty else 0.0

    for state_name, grp in weather_df.groupby("State_Name"):
        s_med = {}
        for col in weather_features:
            if col not in grp.columns:
                continue
            series = pd.to_numeric(grp[col], errors="coerce")
            if col in TEMP_COLUMNS or col in ("rainfall_normal_year_sum", "rainfall_observation_count"):
                valid = series[series > 0]
            else:
                valid = series.dropna()
            if not valid.empty:
                s_med[col] = float(valid.median())
        state_medians[state_name] = s_med

    return global_medians, state_medians


def resolve_weather_context(weather_df, weather_features, state, year, global_medians, state_medians):
    """
    Resolve exact state-year weather (for primary model inference) and a fully
    populated numeric baseline weather dict (for What-If simulation & optimization).
    """
    state_norm = str(state).strip().title()
    year_norm = int(year)

    match = weather_df[
        (weather_df["State_Name"] == state_norm) &
        (weather_df["Crop_Year"] == year_norm)
    ]
    weather_found = not match.empty

    exact_weather = {}
    sim_weather = {}
    s_med = state_medians.get(state_norm, {})
    used_fallback = False

    for col in weather_features:
        raw_val = match.iloc[0][col] if weather_found and col in match.columns else float("nan")
        parsed = _safe_float(raw_val)
        exact_weather[col] = parsed if parsed is not None else float("nan")

        # Simulation baseline needs finite, physically valid numbers
        needs_fill = (
            parsed is None
            or (col in TEMP_COLUMNS and parsed <= 0)
            or (col in ("rainfall_normal_year_sum", "rainfall_observation_count") and parsed <= 0)
        )
        if not needs_fill:
            sim_weather[col] = parsed
        else:
            used_fallback = True
            if col in s_med:
                sim_weather[col] = s_med[col]
            else:
                sim_weather[col] = global_medians.get(col, 0.0)

    # Ensure sensible minimum observation count and temperature ordering
    if sim_weather.get("rainfall_observation_count", 0.0) <= 0:
        sim_weather["rainfall_observation_count"] = 365.0
    if sim_weather.get("temp_avg_maximum_temperature", 0.0) <= sim_weather.get("temp_avg_minimum_temperature", 0.0):
        sim_weather["temp_avg_minimum_temperature"] = max(5.0, sim_weather.get("temp_avg_maximum_temperature", 30.0) - 10.0)

    if weather_found and not used_fallback:
        baseline_source = "historical"
    elif weather_found:
        baseline_source = "partial_historical"
    else:
        baseline_source = "state_average" if s_med else "national_median"

    return exact_weather, sim_weather, weather_found, baseline_source


def apply_climate_deltas(base_weather, delta_temp_c=0.0, delta_rain_pct=0.0):
    """Return a new weather dict shifted by delta_temp_c (°C) and scaled by delta_rain_pct (%)."""
    adjusted = dict(base_weather)

    for col in TEMP_COLUMNS:
        if col in adjusted and adjusted[col] is not None:
            adjusted[col] = float(adjusted[col]) + float(delta_temp_c)

    rain_factor = max(0.0, 1.0 + float(delta_rain_pct) / 100.0)
    base_rain = max(0.0, float(adjusted.get("rainfall_actual_year_sum", 0.0) or 0.0))
    new_rain = base_rain * rain_factor
    adjusted["rainfall_actual_year_sum"] = new_rain

    base_monthly = float(adjusted.get("rainfall_actual_monthly_mean", 0.0) or 0.0)
    if base_monthly > 0:
        adjusted["rainfall_actual_monthly_mean"] = base_monthly * rain_factor
    else:
        adjusted["rainfall_actual_monthly_mean"] = new_rain / 365.0

    normal_rain = float(adjusted.get("rainfall_normal_year_sum", 0.0) or 0.0)
    if normal_rain > 0:
        adjusted["rainfall_deviation_year_mean"] = ((new_rain - normal_rain) / normal_rain) * 100.0

    return adjusted


def apply_target_climate(base_weather, target_avg_max_temp, target_rainfall_mm):
    """Return a weather dict adjusted to target avg max temp (°C) and annual rainfall (mm)."""
    base_max_temp = float(base_weather.get("temp_avg_maximum_temperature", 30.0) or 30.0)
    temp_shift = float(target_avg_max_temp) - base_max_temp

    adjusted = dict(base_weather)
    for col in TEMP_COLUMNS:
        if col in adjusted and adjusted[col] is not None:
            adjusted[col] = float(adjusted[col]) + temp_shift

    new_rain = max(0.0, float(target_rainfall_mm))
    base_rain = float(base_weather.get("rainfall_actual_year_sum", 0.0) or 0.0)
    base_monthly = float(base_weather.get("rainfall_actual_monthly_mean", 0.0) or 0.0)

    # Preserve baseline values exactly when target matches baseline
    if abs(temp_shift) < 1e-6 and abs(new_rain - base_rain) < 1e-6:
        return dict(base_weather)

    adjusted["rainfall_actual_year_sum"] = new_rain
    if base_rain > 0 and base_monthly > 0:
        adjusted["rainfall_actual_monthly_mean"] = base_monthly * (new_rain / base_rain)
    else:
        adjusted["rainfall_actual_monthly_mean"] = new_rain / 365.0

    normal_rain = float(adjusted.get("rainfall_normal_year_sum", 0.0) or 0.0)
    if normal_rain > 0:
        adjusted["rainfall_deviation_year_mean"] = ((new_rain - normal_rain) / normal_rain) * 100.0

    return adjusted


def _build_feature_df(base_row, weather_dict, feature_columns):
    row = {**base_row, **weather_dict}
    return pd.DataFrame([row], columns=feature_columns)


def simulate_what_if(
    models,
    selected_model_name,
    base_row,
    sim_base_weather,
    feature_columns,
    delta_temp_c=0.0,
    delta_rain_pct=0.0,
):
    """Simulate crop yield and production under adjusted temperature (°C) and rainfall (%)."""
    area = float(base_row["Area"])
    baseline_df = _build_feature_df(base_row, sim_base_weather, feature_columns)
    sim_weather = apply_climate_deltas(sim_base_weather, delta_temp_c, delta_rain_pct)
    sim_df = _build_feature_df(base_row, sim_weather, feature_columns)

    baseline_predictions = {
        name: max(0.0, float(model.predict(baseline_df)[0]))
        for name, model in models.items()
    }
    simulated_predictions = {
        name: max(0.0, float(model.predict(sim_df)[0]))
        for name, model in models.items()
    }

    base_yield = baseline_predictions[selected_model_name]
    sim_yield = simulated_predictions[selected_model_name]
    yield_delta = sim_yield - base_yield
    yield_delta_pct = (yield_delta / base_yield * 100.0) if base_yield > 0 else 0.0
    base_rain_mm = float(sim_base_weather.get("rainfall_actual_year_sum", 0.0) or 0.0)

    return {
        "delta_temp_c": round(float(delta_temp_c), 2),
        "delta_rain_pct": round(float(delta_rain_pct), 1),
        "baseline_yield": round(base_yield, 3),
        "baseline_production": round(base_yield * area, 2),
        "simulated_yield": round(sim_yield, 3),
        "simulated_production": round(sim_yield * area, 2),
        "yield_delta": round(yield_delta, 3),
        "yield_delta_pct": round(yield_delta_pct, 1),
        "production_delta": round((sim_yield - base_yield) * area, 2),
        "baseline_weather": {
            "avg_max_temp": round(float(sim_base_weather["temp_avg_maximum_temperature"]), 1),
            "avg_min_temp": round(float(sim_base_weather["temp_avg_minimum_temperature"]), 1),
            "rainfall_annual": round(base_rain_mm, 1),
        },
        "simulated_weather": {
            "avg_max_temp": round(float(sim_weather["temp_avg_maximum_temperature"]), 1),
            "avg_min_temp": round(float(sim_weather["temp_avg_minimum_temperature"]), 1),
            "rainfall_annual": round(float(sim_weather["rainfall_actual_year_sum"]), 1),
        },
        "model_comparison": {
            name: {
                "baseline": round(baseline_predictions[name], 3),
                "simulated": round(simulated_predictions[name], 3),
                "delta": round(simulated_predictions[name] - baseline_predictions[name], 3),
            }
            for name in models
        },
    }


def find_best_yield_conditions(
    model,
    base_row,
    sim_base_weather,
    feature_columns,
    seasons_list,
    current_yield=None,
):
    """
    Search a realistic agro-climatic grid with the trained ML model to find the
    best temperature and rainfall values for peak crop yield, evaluate seasons,
    and pair them with crop-specific agronomic soil conditions.
    """
    area = float(base_row["Area"])
    base_max_temp = float(sim_base_weather["temp_avg_maximum_temperature"])
    base_min_temp = float(sim_base_weather["temp_avg_minimum_temperature"])
    diurnal_spread = max(3.0, base_max_temp - base_min_temp)
    base_rain_mm = float(sim_base_weather.get("rainfall_actual_year_sum", 1000.0) or 1000.0)

    # Realistic Indian agro-climatic grid (including baseline point so optima never underperform baseline)
    temp_vals = {float(t) for t in range(20, 39, 1)}
    temp_vals.add(base_max_temp)
    temp_grid = sorted(temp_vals)

    rain_vals = {300.0, 500.0, 700.0, 900.0, 1100.0, 1300.0, 1500.0, 1750.0, 2000.0, 2300.0, 2600.0}
    if 0 < base_rain_mm <= 4500.0:
        rain_vals.add(base_rain_mm)
    rain_grid = sorted(rain_vals)

    grid_rows = []
    grid_meta = []
    for tmax in temp_grid:
        for rain in rain_grid:
            w = apply_target_climate(sim_base_weather, tmax, rain)
            grid_rows.append({**base_row, **w})
            grid_meta.append((tmax, max(5.0, tmax - diurnal_spread), rain))

    grid_df = pd.DataFrame(grid_rows, columns=feature_columns)
    preds = np.maximum(0.0, model.predict(grid_df))

    best_yield = float(np.max(preds))
    # Choose the central (median) point among tied peak predictions so tree plateaus pick realistic centers
    tie_indices = [i for i, p in enumerate(preds) if float(p) >= best_yield - 1e-6]
    med_t = float(np.median([grid_meta[i][0] for i in tie_indices]))
    med_r = float(np.median([grid_meta[i][2] for i in tie_indices]))
    best_idx = min(
        tie_indices,
        key=lambda i: (abs(grid_meta[i][0] - med_t) / 10.0) + (abs(grid_meta[i][2] - med_r) / 1000.0),
    )
    best_yield = float(preds[best_idx])
    opt_max_temp, opt_min_temp, opt_rain = grid_meta[best_idx]
    opt_mean_temp = (opt_max_temp + opt_min_temp) / 2.0

    # Near-optimal band (>= 95% of peak predicted yield)
    threshold = best_yield * 0.95
    near_best = [meta for meta, p in zip(grid_meta, preds) if float(p) >= threshold]
    if not near_best:
        near_best = [grid_meta[best_idx]]

    temp_max_low = min(m[0] for m in near_best)
    temp_max_high = max(m[0] for m in near_best)
    temp_min_low = min(m[1] for m in near_best)
    temp_min_high = max(m[1] for m in near_best)
    rain_low = min(m[2] for m in near_best)
    rain_high = max(m[2] for m in near_best)

    # Evaluate seasons under the optimal climate to identify highest-yielding season
    best_season = base_row["Season"]
    best_season_yield = best_yield
    season_scores = []
    if seasons_list:
        opt_weather = apply_target_climate(sim_base_weather, opt_max_temp, opt_rain)
        season_rows = [{**base_row, "Season": s, **opt_weather} for s in seasons_list]
        s_preds = np.maximum(0.0, model.predict(pd.DataFrame(season_rows, columns=feature_columns)))
        for s, sp in zip(seasons_list, s_preds):
            sp_val = float(sp)
            season_scores.append({"season": s, "yield": round(sp_val, 3)})
            if sp_val > best_season_yield:
                best_season_yield = sp_val
                best_season = s
        season_scores.sort(key=lambda item: -item["yield"])

    if current_yield is None:
        base_df = _build_feature_df(base_row, sim_base_weather, feature_columns)
        current_yield = max(0.0, float(model.predict(base_df)[0]))

    potential_gain = best_yield - float(current_yield)
    potential_gain_pct = (potential_gain / float(current_yield) * 100.0) if current_yield > 0 else 0.0

    rec_delta_temp = round(opt_max_temp - base_max_temp, 1)
    rec_delta_rain_pct = round(((opt_rain - base_rain_mm) / base_rain_mm) * 100.0, 0) if base_rain_mm > 0 else 0.0
    # Clamp suggested what-if deltas within UI slider bounds
    rec_delta_temp_clamped = max(-5.0, min(5.0, rec_delta_temp))
    rec_delta_rain_clamped = max(-50.0, min(100.0, rec_delta_rain_pct))

    soil_profile = get_soil_profile(base_row["Crop"])

    return {
        "optimal_yield": round(best_yield, 3),
        "optimal_production": round(best_yield * area, 2),
        "current_yield": round(float(current_yield), 3),
        "potential_gain": round(potential_gain, 3),
        "potential_gain_pct": round(potential_gain_pct, 1),
        "temperature": {
            "optimal_avg_max_c": round(opt_max_temp, 1),
            "optimal_avg_min_c": round(opt_min_temp, 1),
            "optimal_mean_c": round(opt_mean_temp, 1),
            "max_temp_range_c": f"{temp_max_low:.1f} - {temp_max_high:.1f}",
            "min_temp_range_c": f"{temp_min_low:.1f} - {temp_min_high:.1f}",
        },
        "rainfall": {
            "optimal_annual_mm": round(opt_rain, 0),
            "optimal_monthly_mean_mm": round(opt_rain / 12.0, 1),
            "range_mm": f"{rain_low:.0f} - {rain_high:.0f}",
        },
        "season": {
            "selected_season": base_row["Season"],
            "best_season": best_season,
            "best_season_yield": round(best_season_yield, 3),
            "season_ranking": season_scores[:4],
        },
        "soil": soil_profile,
        "recommended_what_if": {
            "delta_temp_c": rec_delta_temp_clamped,
            "delta_rain_pct": rec_delta_rain_clamped,
            "exact_delta_temp_c": rec_delta_temp,
            "exact_delta_rain_pct": rec_delta_rain_pct,
        },
    }
