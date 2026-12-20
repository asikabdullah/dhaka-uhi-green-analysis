"""End-to-end execution script: Real 2015-2025 Landsat 8/9 ingestion, Geospatial ML, Figures & Notebook."""

from __future__ import annotations

import json
from pathlib import Path

from affine import Affine
import nbformat as nbf
import numpy as np
import pandas as pd

from src.dhaka_zones import get_dhaka_zones_gdf
from src.ml_model import (
    forecast_zones_to_year,
    save_model_bundle,
    simulate_greening_intervention,
    train_uhi_model,
)
from src.plotting import generate_all_report_figures
from src.stac_fetcher import run_dhaka_10yr_ingestion

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data" / "processed"
FIG_DIR = ROOT_DIR / "outputs" / "figures"
NB_DIR = ROOT_DIR / "notebooks"


def _load_cached_snapshot(year: int) -> dict:
    npz = np.load(DATA_DIR / "rasters" / f"dhaka_{year}.npz", allow_pickle=False)
    t_vals = npz["transform"]
    transform = Affine(t_vals[0], t_vals[1], t_vals[2], t_vals[3], t_vals[4], t_vals[5])
    return {
        "year": year,
        "date": str(npz["date"]),
        "scene_id": str(npz["scene_id"]),
        "ndvi": npz["ndvi"],
        "ndbi": npz["ndbi"],
        "ndwi": npz["ndwi"],
        "lst_c": npz["lst_c"],
        "clear_mask": npz["clear_mask"].astype(bool),
        "water_mask": npz["water_mask"].astype(bool),
        "transform": transform,
        "crs": str(npz["crs"]),
    }


def _build_research_notebook(summary: dict) -> Path:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    nb_path = NB_DIR / "dhaka_uhi_10yr_analysis.ipynb"

    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# Capital Dhaka: 10-Year Urban Heat Island (LST) & Green Cover (NDVI) Geospatial ML Analysis\n\n"
            "This notebook analyzes **real USGS Landsat 8 & 9 Collection 2 Level-2** satellite observations over "
            "**Capital Dhaka (2015–2025)** across 14 metropolitan zones, quantifies vegetation & wetland loss, "
            "and trains a Geospatial Machine Learning ensemble to forecast **2030 heat-risk hotspots** and simulate "
            "urban greening interventions."
        ),
        nbf.v4.new_code_cell(
            "import sys\n"
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "import geopandas as gpd\n"
            "import matplotlib.pyplot as plt\n"
            "from IPython.display import Image, display\n\n"
            "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "sys.path.insert(0, str(ROOT))\n\n"
            "panel_df = pd.read_csv(ROOT / 'data/processed/dhaka_uhi_10yr_panel.csv')\n"
            "manifest_df = pd.read_csv(ROOT / 'data/processed/stac_scene_manifest.csv')\n"
            "forecast_df = pd.read_csv(ROOT / 'data/processed/dhaka_2030_forecast.csv')\n"
            "sim_df = pd.read_csv(ROOT / 'data/processed/dhaka_greening_simulation_15pct.csv')\n"
            "manifest_df"
        ),
        nbf.v4.new_markdown_cell(
            "## 1. 10-Year Satellite Raster Comparison (2015 vs 2025)\n"
            f"- **Scenes analyzed:** {summary['num_years']} annual dry/pre-monsoon Landsat 8/9 scenes ({summary['start_year']}–{summary['end_year']})\n"
            f"- **Citywide Green Cover change:** {summary['city_green_2015_pct']:.1f}% → {summary['city_green_2025_pct']:.1f}% "
            f"({summary['city_green_delta_pct']:+.1f} percentage points)\n"
            f"- **Hottest 2025 Zone:** {summary['hottest_zone_2025']} ({summary['hottest_lst_2025_c']:.2f} °C)"
        ),
        nbf.v4.new_code_cell(
            "display(Image(filename=str(ROOT / 'outputs/figures/01_dhaka_satellite_comparison_maps.png')))"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Zone-Level Green Loss & Physical NDVI–LST Coupling"
        ),
        nbf.v4.new_code_cell(
            "display(Image(filename=str(ROOT / 'outputs/figures/02_zone_green_loss_and_ndvi_lst_coupling.png')))"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Geospatial ML Validation & Permutation Feature Importance\n"
            f"- **Leave-One-Year-Out CV $R^2$:** `{summary['cv_metrics']['r2']}`\n"
            f"- **Out-of-Sample RMSE:** `{summary['cv_metrics']['rmse_c']} °C` | **MAE:** `{summary['cv_metrics']['mae_c']} °C`"
        ),
        nbf.v4.new_code_cell(
            "display(Image(filename=str(ROOT / 'outputs/figures/03_ml_validation_and_feature_importance.png')))"
        ),
        nbf.v4.new_markdown_cell(
            "## 4. 2030 Heat-Risk Forecast & Counterfactual '+15% Green Canopy' Simulator"
        ),
        nbf.v4.new_code_cell(
            "display(Image(filename=str(ROOT / 'outputs/figures/04_2030_forecast_and_greening_cooling.png')))\n"
            "forecast_df[['zone_id', 'zone_name', 'latest_green_cover_pct', 'projected_green_cover_pct', 'latest_lst_c', 'projected_lst_c', 'risk_tier']]"
        ),
    ]
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    return nb_path


def main(start_year: int = 2015, end_year: int = 2025, force_download: bool = False) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    panel_csv = DATA_DIR / "dhaka_uhi_10yr_panel.csv"
    manifest_csv = DATA_DIR / "stac_scene_manifest.csv"

    if force_download or not panel_csv.exists():
        print(f"Fetching real USGS Landsat 8/9 C2L2 scenes over Capital Dhaka ({start_year}-{end_year})...", flush=True)
        panel_df, manifest_df = run_dhaka_10yr_ingestion(DATA_DIR, start_year=start_year, end_year=end_year)
    else:
        print("Loading cached Dhaka 10-year Landsat panel...", flush=True)
        panel_df = pd.read_csv(panel_csv)
        manifest_df = pd.read_csv(manifest_csv)

    print("Training Geospatial ML UHI model with Leave-One-Year-Out cross-validation...", flush=True)
    bundle = train_uhi_model(panel_df)
    save_model_bundle(bundle, str(DATA_DIR / "uhi_ml_bundle.joblib"))

    latest_yr = int(panel_df["year"].max())
    earliest_yr = int(panel_df["year"].min())
    latest_df = panel_df[panel_df["year"] == latest_yr].copy()
    earliest_df = panel_df[panel_df["year"] == earliest_yr].copy()

    forecast_df = forecast_zones_to_year(bundle, panel_df, target_year=2030)
    forecast_df.to_csv(DATA_DIR / "dhaka_2030_forecast.csv", index=False)

    sim_df = simulate_greening_intervention(bundle, latest_df, green_increase_pct=15.0, water_restore_pct=2.0)
    sim_df.to_csv(DATA_DIR / "dhaka_greening_simulation_15pct.csv", index=False)

    zones_gdf = get_dhaka_zones_gdf()
    snap_early = _load_cached_snapshot(earliest_yr)
    snap_late = _load_cached_snapshot(latest_yr)

    print("Rendering publication-grade geospatial & ML report figures...", flush=True)
    figs = generate_all_report_figures(
        out_dir=FIG_DIR,
        zones_gdf=zones_gdf,
        snap_early=snap_early,
        snap_late=snap_late,
        panel_df=panel_df,
        model_bundle=bundle,
        forecast_df=forecast_df,
        sim_df=sim_df,
    )

    hottest_row = latest_df.sort_values("mean_lst_c", ascending=False).iloc[0]
    coolest_row = latest_df.sort_values("mean_lst_c", ascending=True).iloc[0]

    summary = {
        "start_year": earliest_yr,
        "end_year": latest_yr,
        "num_years": int(panel_df["year"].nunique()),
        "num_zones": int(panel_df["zone_id"].nunique()),
        "city_green_2015_pct": round(float(earliest_df["green_cover_pct"].mean()), 2),
        "city_green_2025_pct": round(float(latest_df["green_cover_pct"].mean()), 2),
        "city_green_delta_pct": round(float(latest_df["green_cover_pct"].mean() - earliest_df["green_cover_pct"].mean()), 2),
        "city_ndvi_2015": round(float(earliest_df["mean_ndvi"].mean()), 4),
        "city_ndvi_2025": round(float(latest_df["mean_ndvi"].mean()), 4),
        "hottest_zone_2025": str(hottest_row["zone_name"]),
        "hottest_lst_2025_c": round(float(hottest_row["mean_lst_c"]), 2),
        "coolest_zone_2025": str(coolest_row["zone_name"]),
        "coolest_lst_2025_c": round(float(coolest_row["mean_lst_c"]), 2),
        "uhi_spread_2025_c": round(float(hottest_row["mean_lst_c"] - coolest_row["mean_lst_c"]), 2),
        "avg_cooling_15pct_greening_c": round(float(sim_df["delta_lst_c"].mean()), 3),
        "max_cooling_15pct_greening_c": round(float(sim_df["delta_lst_c"].min()), 3),
        "cv_metrics": bundle["cv_metrics"],
        "top_features": bundle["feature_importances"].to_dict(orient="records"),
        "figures": [str(p.relative_to(ROOT_DIR)) for p in figs],
    }

    with open(DATA_DIR / "ml_metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    nb_path = _build_research_notebook(summary)
    print(f"Saved summary JSON & notebook: {nb_path}", flush=True)
    print("Pipeline complete!", flush=True)


if __name__ == "__main__":
    main()
