import numpy as np
import pandas as pd
import pytest


def _make_synthetic_dhaka_panel() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    zones = [
        ("Z01", "Tejgaon Industrial", 23.765, 90.400, 0.11, 0.18),
        ("Z02", "Mirpur Botanical", 23.815, 90.352, 0.36, -0.14),
        ("Z03", "Bashundhara Badda", 23.815, 90.435, 0.29, -0.05),
        ("Z04", "Old Dhaka", 23.715, 90.405, 0.09, 0.21),
        ("Z05", "Dhanmondi Ramna", 23.745, 90.385, 0.24, -0.01),
        ("Z06", "Purbachal", 23.845, 90.475, 0.34, -0.11),
    ]
    for year in range(2016, 2026):
        t = year - 2016
        seasonal_base = 31.5 + 0.12 * t + rng.normal(0, 0.25)
        for zid, zname, lat, lon, ndvi0, ndbi0 in zones:
            decay = 0.012 * t if zid in ("Z03", "Z06") else 0.004 * t
            ndvi = np.clip(ndvi0 - decay + rng.normal(0, 0.008), 0.04, 0.55)
            ndbi = np.clip(ndbi0 + 0.9 * decay + rng.normal(0, 0.008), -0.30, 0.35)
            ndwi = np.clip(-0.08 - 0.3 * decay + rng.normal(0, 0.005), -0.35, 0.25)
            green_pct = np.clip((ndvi - 0.08) * 180.0, 1.0, 85.0)
            built_pct = np.clip((ndbi + 0.18) * 190.0, 5.0, 95.0)
            water_pct = np.clip((ndwi + 0.15) * 60.0, 0.5, 25.0)

            # Physical UHI relationship: lower NDVI & higher NDBI -> higher LST
            lst_c = (
                seasonal_base
                - 11.5 * ndvi
                + 8.5 * ndbi
                - 0.04 * water_pct
                + rng.normal(0, 0.18)
            )
            rows.append(
                {
                    "year": year,
                    "day_of_year": 95,
                    "zone_id": zid,
                    "zone_name": zname,
                    "centroid_lat": lat,
                    "centroid_lon": lon,
                    "mean_ndvi": ndvi,
                    "green_cover_pct": green_pct,
                    "mean_ndbi": ndbi,
                    "builtup_pct": built_pct,
                    "mean_ndwi": ndwi,
                    "water_pct": water_pct,
                    "mean_lst_c": lst_c,
                }
            )
    return pd.DataFrame(rows)


def test_train_uhi_model_and_cross_validation():
    from src.ml_model import train_uhi_model

    df = _make_synthetic_dhaka_panel()
    bundle = train_uhi_model(df)

    assert "model" in bundle
    assert "cv_metrics" in bundle
    assert "feature_importances" in bundle
    assert bundle["cv_metrics"]["r2"] > 0.75
    assert bundle["cv_metrics"]["rmse_c"] < 1.0


def test_what_if_greening_simulation_reduces_lst():
    from src.ml_model import simulate_greening_intervention, train_uhi_model

    df = _make_synthetic_dhaka_panel()
    bundle = train_uhi_model(df)
    latest = df[df["year"] == 2025].copy()

    sim_df = simulate_greening_intervention(bundle, latest, green_increase_pct=20.0)
    assert "simulated_lst_c" in sim_df.columns
    assert "delta_lst_c" in sim_df.columns
    # Adding 20% green canopy must cool urban heat islands on average
    assert sim_df["delta_lst_c"].mean() < -0.3


def test_forecast_zones_to_2030():
    from src.ml_model import forecast_zones_to_year, train_uhi_model

    df = _make_synthetic_dhaka_panel()
    bundle = train_uhi_model(df)
    forecast_2030 = forecast_zones_to_year(bundle, df, target_year=2030)

    assert len(forecast_2030) == df["zone_id"].nunique()
    assert {"zone_id", "projected_ndvi", "projected_lst_c", "lst_change_vs_latest_c", "risk_tier"}.issubset(
        set(forecast_2030.columns)
    )
    # Rapidly urbanizing Bashundhara (Z03) should project warmer in 2030 than 2025
    z03_latest = df[(df["zone_id"] == "Z03") & (df["year"] == 2025)]["mean_lst_c"].iloc[0]
    z03_2030 = forecast_2030[forecast_2030["zone_id"] == "Z03"]["projected_lst_c"].iloc[0]
    assert z03_2030 > z03_latest
