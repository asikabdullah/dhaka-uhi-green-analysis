import numpy as np
import pandas as pd
from rasterio.transform import from_bounds

from src.dhaka_zones import get_dhaka_zones_gdf
from src.ml_model import forecast_zones_to_year, simulate_greening_intervention, train_uhi_model
from tests.test_ml_model import _make_synthetic_dhaka_panel


def test_generate_all_figures_creates_pngs(tmp_path):
    from src.plotting import generate_all_report_figures

    zones_gdf = get_dhaka_zones_gdf()
    panel_df = _make_synthetic_dhaka_panel()
    bundle = train_uhi_model(panel_df)
    latest_df = panel_df[panel_df["year"] == panel_df["year"].max()].copy()
    forecast_df = forecast_zones_to_year(bundle, panel_df, target_year=2030)
    sim_df = simulate_greening_intervention(bundle, latest_df, green_increase_pct=15.0)

    h, w = 80, 80
    t = from_bounds(90.33, 23.69, 90.51, 23.90, w, h)
    snap_early = {
        "year": 2015,
        "date": "2015-03-28",
        "ndvi": np.full((h, w), 0.28, dtype=np.float32),
        "lst_c": np.full((h, w), 31.5, dtype=np.float32),
        "transform": t,
        "crs": "EPSG:4326",
    }
    snap_late = {
        "year": 2025,
        "date": "2025-04-02",
        "ndvi": np.full((h, w), 0.19, dtype=np.float32),
        "lst_c": np.full((h, w), 35.2, dtype=np.float32),
        "transform": t,
        "crs": "EPSG:4326",
    }

    saved = generate_all_report_figures(
        out_dir=tmp_path,
        zones_gdf=zones_gdf,
        snap_early=snap_early,
        snap_late=snap_late,
        panel_df=panel_df,
        model_bundle=bundle,
        forecast_df=forecast_df,
        sim_df=sim_df,
    )

    assert len(saved) == 4
    for p in saved:
        assert p.exists() and p.stat().st_size > 10_000
