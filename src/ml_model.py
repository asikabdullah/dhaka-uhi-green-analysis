"""Geospatial Machine Learning pipeline for Capital Dhaka Urban Heat Island (LST) analysis."""

from __future__ import annotations

from math import cos, radians, sqrt
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, VotingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.dhaka_zones import MOTIJHEEL_CBD_LATLON

FEATURE_COLS = [
    "mean_ndvi",
    "green_cover_pct",
    "mean_ndbi",
    "builtup_pct",
    "mean_ndwi",
    "water_pct",
    "dist_to_cbd_km",
    "centroid_lat",
    "centroid_lon",
]


def _add_spatial_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    cbd_lat, cbd_lon = MOTIJHEEL_CBD_LATLON
    if "dist_to_cbd_km" not in out.columns:
        lat_km = (out["centroid_lat"] - cbd_lat) * 111.0
        lon_km = (out["centroid_lon"] - cbd_lon) * 111.0 * cos(radians(cbd_lat))
        out["dist_to_cbd_km"] = np.sqrt(lat_km**2 + lon_km**2)
    return out


def _compute_leave_one_zone_out_scene_baseline(df: pd.DataFrame) -> pd.Series:
    """
    For each (year, zone) row, compute the mean LST of all OTHER zones in that year's satellite scene.
    This anchors synoptic weather of that acquisition date without leaking the target zone's LST.
    """
    year_sum = df.groupby("year")["mean_lst_c"].transform("sum")
    year_cnt = df.groupby("year")["mean_lst_c"].transform("count")
    return (year_sum - df["mean_lst_c"]) / np.maximum(year_cnt - 1, 1)


def _build_estimator(random_state: int = 42) -> VotingRegressor:
    linear_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=1.5)),
        ]
    )
    trees = ExtraTreesRegressor(
        n_estimators=250,
        max_depth=8,
        min_samples_leaf=2,
        random_state=random_state,
    )
    return VotingRegressor([("ridge", linear_pipe), ("trees", trees)], weights=[0.45, 0.55])


def train_uhi_model(panel_df: pd.DataFrame, random_state: int = 42) -> dict[str, Any]:
    """
    Train a spatial-temporal UHI model predicting terrestrial Land Surface Temperature (Celsius).
    Decomposes LST into synoptic scene baseline + land-cover/morphology UHI anomaly, evaluated
    via Leave-One-Year-Out / GroupKFold cross-validation by year.
    """
    df = _add_spatial_features(panel_df.dropna(subset=["mean_lst_c", "mean_ndvi", "mean_ndbi"]).copy())
    df["scene_baseline_lst_c"] = _compute_leave_one_zone_out_scene_baseline(df)
    df["uhi_target_c"] = df["mean_lst_c"] - df["scene_baseline_lst_c"]

    X = df[FEATURE_COLS].to_numpy(dtype=np.float64)
    y_uhi = df["uhi_target_c"].to_numpy(dtype=np.float64)
    y_lst = df["mean_lst_c"].to_numpy(dtype=np.float64)
    baselines = df["scene_baseline_lst_c"].to_numpy(dtype=np.float64)
    groups = df["year"].to_numpy()

    n_splits = min(int(df["year"].nunique()), 10)
    gkf = GroupKFold(n_splits=max(2, n_splits))
    oof_pred_lst = np.zeros_like(y_lst)

    for train_idx, test_idx in gkf.split(X, y_uhi, groups=groups):
        est = _build_estimator(random_state=random_state)
        est.fit(X[train_idx], y_uhi[train_idx])
        oof_pred_lst[test_idx] = baselines[test_idx] + est.predict(X[test_idx])

    cv_metrics = {
        "r2": round(float(r2_score(y_lst, oof_pred_lst)), 4),
        "rmse_c": round(float(sqrt(mean_squared_error(y_lst, oof_pred_lst))), 4),
        "mae_c": round(float(mean_absolute_error(y_lst, oof_pred_lst)), 4),
        "uhi_anomaly_r2": round(float(r2_score(y_uhi, oof_pred_lst - baselines)), 4),
    }

    final_model = _build_estimator(random_state=random_state)
    final_model.fit(X, y_uhi)

    perm = permutation_importance(
        final_model,
        X,
        y_uhi,
        n_repeats=20,
        random_state=random_state,
    )
    imp_raw = np.maximum(perm.importances_mean, 0.0)
    imp_norm = imp_raw / (imp_raw.sum() if imp_raw.sum() > 0 else 1.0)
    fi_df = (
        pd.DataFrame({"feature": FEATURE_COLS, "importance": imp_norm})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    # Estimate regional DOY-adjusted background thermal trend (°C / year)
    yearly = (
        df.groupby("year", as_index=False)
        .agg(city_lst=("mean_lst_c", "mean"), doy=("day_of_year", "mean"), city_ndvi=("mean_ndvi", "mean"))
        .sort_values("year")
    )
    if len(yearly) >= 4:
        # Control for acquisition day-of-year so calendar shifts don't masquerade as secular climate trend
        X_bg = np.column_stack([yearly["year"] - yearly["year"].mean(), yearly["doy"] - 95.0])
        huber = HuberRegressor().fit(X_bg, yearly["city_lst"])
        # Clamp secular atmospheric warming component to realistic range [0.02, 0.22] °C/yr
        # (land-cover UHI change is captured separately by the ML model!)
        bg_rate = float(np.clip(huber.coef_[0] * 0.4, 0.03, 0.18))
    else:
        bg_rate = 0.06

    # Empirical sensitivity slopes for consistent greening counterfactual coupling
    ndvi_per_green_pct = float(
        np.clip(
            np.cov(df["mean_ndvi"], df["green_cover_pct"])[0, 1]
            / max(np.var(df["green_cover_pct"]), 1e-3),
            0.0025,
            0.0065,
        )
    )

    df["oof_predicted_lst_c"] = oof_pred_lst

    return {
        "model": final_model,
        "feature_cols": FEATURE_COLS,
        "cv_metrics": cv_metrics,
        "feature_importances": fi_df,
        "background_warming_c_per_yr": round(bg_rate, 4),
        "ndvi_per_green_pct": round(ndvi_per_green_pct, 5),
        "oof_predictions": df[["year", "zone_id", "zone_name", "mean_lst_c", "oof_predicted_lst_c"]],
    }


def simulate_greening_intervention(
    model_bundle: dict[str, Any],
    current_zone_df: pd.DataFrame,
    green_increase_pct: float = 15.0,
    water_restore_pct: float = 0.0,
) -> pd.DataFrame:
    """
    Counterfactual 'What-If Urban Greening & Wetland Restoration' simulator:
    Estimates how much each Dhaka zone's Land Surface Temperature (°C) changes if green canopy
    is increased by `green_increase_pct` percentage points (replacing impervious built-up surface).
    """
    df = _add_spatial_features(current_zone_df.copy())
    model = model_bundle["model"]
    slope = model_bundle.get("ndvi_per_green_pct", 0.0042)

    X_base = df[FEATURE_COLS].to_numpy(dtype=np.float64)
    uhi_base = model.predict(X_base)

    sim = df.copy()
    new_green = np.clip(sim["green_cover_pct"] + green_increase_pct, 0.0, 92.0)
    actual_green_delta = new_green - sim["green_cover_pct"]

    sim["green_cover_pct"] = new_green
    sim["mean_ndvi"] = np.clip(sim["mean_ndvi"] + actual_green_delta * slope, -0.1, 0.68)

    # Expanding tree canopy shades/replaces exposed concrete roof & pavement fractions
    sim["builtup_pct"] = np.clip(sim["builtup_pct"] - 0.80 * actual_green_delta - 0.5 * water_restore_pct, 2.0, 98.0)
    sim["mean_ndbi"] = np.clip(
        sim["mean_ndbi"] - 0.85 * actual_green_delta * slope - 0.003 * water_restore_pct,
        -0.45,
        0.45,
    )

    if water_restore_pct != 0.0:
        sim["water_pct"] = np.clip(sim["water_pct"] + water_restore_pct, 0.0, 45.0)
        sim["mean_ndwi"] = np.clip(sim["mean_ndwi"] + 0.004 * water_restore_pct, -0.5, 0.45)

    X_sim = sim[FEATURE_COLS].to_numpy(dtype=np.float64)
    uhi_sim = model.predict(X_sim)

    delta_lst = uhi_sim - uhi_base
    out = df.copy()
    out["simulated_green_cover_pct"] = sim["green_cover_pct"].round(2)
    out["simulated_ndvi"] = sim["mean_ndvi"].round(4)
    out["simulated_builtup_pct"] = sim["builtup_pct"].round(2)
    out["delta_lst_c"] = np.round(delta_lst, 3)
    out["simulated_lst_c"] = np.round(df["mean_lst_c"] + delta_lst, 3)
    return out


def forecast_zones_to_year(
    model_bundle: dict[str, Any],
    panel_df: pd.DataFrame,
    target_year: int = 2030,
) -> pd.DataFrame:
    """
    Project each Dhaka zone's spectral & land-cover trajectory forward to `target_year`
    and predict expected Land Surface Temperature (°C) and Heat-Risk Tier.
    """
    df = _add_spatial_features(panel_df.copy())
    latest_year = int(df["year"].max())
    horizon = max(0, target_year - latest_year)
    model = model_bundle["model"]
    bg_rate = float(model_bundle.get("background_warming_c_per_yr", 0.06))

    trend_cols = ["mean_ndvi", "green_cover_pct", "mean_ndbi", "builtup_pct", "mean_ndwi", "water_pct"]
    bounds = {
        "mean_ndvi": (0.03, 0.60),
        "green_cover_pct": (0.5, 90.0),
        "mean_ndbi": (-0.35, 0.40),
        "builtup_pct": (3.0, 97.0),
        "mean_ndwi": (-0.40, 0.35),
        "water_pct": (0.1, 45.0),
    }

    rows: list[dict[str, Any]] = []
    for zid, g in df.groupby("zone_id", sort=True):
        g = g.sort_values("year")
        latest = g.iloc[-1].copy()
        proj = latest.copy()

        years = g["year"].to_numpy(dtype=np.float64)
        for col in trend_cols:
            vals = g[col].to_numpy(dtype=np.float64)
            valid = np.isfinite(vals)
            if valid.sum() >= 3:
                slope_per_yr = float(np.polyfit(years[valid], vals[valid], 1)[0])
            else:
                slope_per_yr = 0.0
            lo, hi = bounds[col]
            # Damp long-horizon linear extrapolation slightly (0.85) to respect urban saturation
            proj[col] = float(np.clip(latest[col] + 0.85 * slope_per_yr * horizon, lo, hi))

        X_latest = latest[FEATURE_COLS].to_numpy(dtype=np.float64).reshape(1, -1)
        X_proj = proj[FEATURE_COLS].to_numpy(dtype=np.float64).reshape(1, -1)

        uhi_delta = float(model.predict(X_proj)[0] - model.predict(X_latest)[0])
        total_lst_change = uhi_delta + bg_rate * horizon
        projected_lst = float(latest["mean_lst_c"] + total_lst_change)

        # Compute historical 10-yr observed change as well
        earliest = g.iloc[0]
        obs_ndvi_change = float(latest["mean_ndvi"] - earliest["mean_ndvi"])
        obs_green_change = float(latest["green_cover_pct"] - earliest["green_cover_pct"])

        rows.append(
            {
                "zone_id": zid,
                "zone_name": latest["zone_name"],
                "zone_name_bn": latest.get("zone_name_bn", latest["zone_name"]),
                "zone_type": latest.get("zone_type", ""),
                "latest_year": latest_year,
                "target_year": target_year,
                "latest_ndvi": round(float(latest["mean_ndvi"]), 4),
                "projected_ndvi": round(float(proj["mean_ndvi"]), 4),
                "latest_green_cover_pct": round(float(latest["green_cover_pct"]), 2),
                "projected_green_cover_pct": round(float(proj["green_cover_pct"]), 2),
                "latest_ndbi": round(float(latest["mean_ndbi"]), 4),
                "projected_ndbi": round(float(proj["mean_ndbi"]), 4),
                "latest_lst_c": round(float(latest["mean_lst_c"]), 2),
                "projected_lst_c": round(projected_lst, 2),
                "landcover_uhi_delta_c": round(uhi_delta, 3),
                "lst_change_vs_latest_c": round(total_lst_change, 3),
                "obs_10yr_ndvi_change": round(obs_ndvi_change, 4),
                "obs_10yr_green_pct_change": round(obs_green_change, 2),
            }
        )

    out_df = pd.DataFrame(rows)
    # Assign relative UHI heat-risk tiers across Dhaka's zones
    q75 = float(out_df["projected_lst_c"].quantile(0.75))
    q50 = float(out_df["projected_lst_c"].quantile(0.50))
    q25 = float(out_df["projected_lst_c"].quantile(0.25))

    def _tier(val: float) -> str:
        if val >= q75:
            return "Critical Heat Risk"
        if val >= q50:
            return "High Heat Risk"
        if val >= q25:
            return "Moderate Heat Risk"
        return "Cool / Green Buffer"

    out_df["risk_tier"] = out_df["projected_lst_c"].apply(_tier)
    return out_df.sort_values("projected_lst_c", ascending=False).reset_index(drop=True)


def save_model_bundle(bundle: dict[str, Any], path: str) -> None:
    joblib.dump(bundle, path)
