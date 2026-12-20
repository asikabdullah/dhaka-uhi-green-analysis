"""Publication-grade geospatial & ML report figures for Capital Dhaka UHI & Green Cover."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from affine import Affine


def _raster_extent(shape: tuple[int, int], transform: Affine) -> list[float]:
    h, w = shape
    left = transform.c
    top = transform.f
    right = left + w * transform.a
    bottom = top + h * transform.e
    return [min(left, right), max(left, right), min(bottom, top), max(bottom, top)]


def _align_to_shape(arr: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    if arr.shape == target_shape:
        return arr
    # Nearest-neighbor index resize without external dependencies
    r_idx = np.linspace(0, arr.shape[0] - 1, target_shape[0]).astype(int)
    c_idx = np.linspace(0, arr.shape[1] - 1, target_shape[1]).astype(int)
    return arr[np.ix_(r_idx, c_idx)]


def generate_all_report_figures(
    out_dir: str | Path,
    zones_gdf: gpd.GeoDataFrame,
    snap_early: dict[str, Any],
    snap_late: dict[str, Any],
    panel_df: pd.DataFrame,
    model_bundle: dict[str, Any],
    forecast_df: pd.DataFrame,
    sim_df: pd.DataFrame,
) -> list[Path]:
    """Generate 4 high-resolution report PNGs and return their file paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "figure.facecolor": "white",
        }
    )

    # 1. 2x3 Satellite Raster Comparison Map (Baseline vs Latest)
    fig1_path = out / "01_dhaka_satellite_comparison_maps.png"
    crs_early = snap_early["crs"]
    crs_late = snap_late["crs"]
    zones_e = zones_gdf.to_crs(crs_early)
    zones_l = zones_gdf.to_crs(crs_late)

    ndvi_e = snap_early["ndvi"]
    ndvi_l = _align_to_shape(snap_late["ndvi"], ndvi_e.shape)
    ndvi_diff = ndvi_l - ndvi_e

    lst_e = snap_early["lst_c"]
    lst_l_orig = snap_late["lst_c"]
    lst_l_aligned = _align_to_shape(lst_l_orig, lst_e.shape)
    uhi_e = lst_e - np.nanmean(lst_e)
    uhi_l_aligned = lst_l_aligned - np.nanmean(lst_l_aligned)
    uhi_shift = uhi_l_aligned - uhi_e

    ext_e = _raster_extent(ndvi_e.shape, snap_early["transform"])
    ext_l = _raster_extent(lst_l_orig.shape, snap_late["transform"])

    fig, axes = plt.subplots(2, 3, figsize=(16, 10.5), constrained_layout=True)
    fig.suptitle(
        f"Capital Dhaka: 10-Year Satellite Green Cover (NDVI) & Urban Heat Island Shift "
        f"({snap_early['year']} vs {snap_late['year']})",
        fontsize=14,
        fontweight="bold",
    )

    panels = [
        (axes[0, 0], ndvi_e, ext_e, zones_e, "RdYlGn", -0.05, 0.45, f"NDVI ({snap_early['date']})", "NDVI"),
        (axes[0, 1], snap_late["ndvi"], ext_l, zones_l, "RdYlGn", -0.05, 0.45, f"NDVI ({snap_late['date']})", "NDVI"),
        (axes[0, 2], ndvi_diff, ext_e, zones_e, "BrBG", -0.22, 0.22, f"10-Yr Green Change (ΔNDVI)", "ΔNDVI"),
        (axes[1, 0], lst_e, ext_e, zones_e, "Spectral_r", np.nanpercentile(lst_e, 3), np.nanpercentile(lst_e, 97), f"LST °C ({snap_early['date']})", "°C"),
        (axes[1, 1], lst_l_orig, ext_l, zones_l, "Spectral_r", np.nanpercentile(lst_l_orig, 3), np.nanpercentile(lst_l_orig, 97), f"LST °C ({snap_late['date']})", "°C"),
        (axes[1, 2], uhi_shift, ext_e, zones_e, "coolwarm", -3.5, 3.5, "10-Yr Local UHI Intensification (ΔUHI °C)", "Δ°C"),
    ]

    for ax, arr, ext, zgdf, cmap, vmin, vmax, title, clabel in panels:
        if vmin == vmax:
            vmin, vmax = vmin - 1.0, vmax + 1.0
        im = ax.imshow(arr, extent=ext, origin="upper", cmap=cmap, vmin=vmin, vmax=vmax)
        zgdf.boundary.plot(ax=ax, color="#1f2937", linewidth=0.8, alpha=0.85)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02, label=clabel)

    fig.savefig(fig1_path, dpi=200)
    plt.close(fig)
    saved_paths.append(fig1_path)

    # 2. Zone 10-Yr Green Loss & NDVI-LST Physical Coupling
    fig2_path = out / "02_zone_green_loss_and_ndvi_lst_coupling.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), constrained_layout=True)

    y_min, y_max = int(panel_df["year"].min()), int(panel_df["year"].max())
    early_z = panel_df[panel_df["year"] == y_min].set_index("zone_id")
    late_z = panel_df[panel_df["year"] == y_max].set_index("zone_id")
    common_ids = early_z.index.intersection(late_z.index)
    comp = pd.DataFrame(
        {
            "zone_name": late_z.loc[common_ids, "zone_name"],
            "green_change_pct": late_z.loc[common_ids, "green_cover_pct"] - early_z.loc[common_ids, "green_cover_pct"],
        }
    ).sort_values("green_change_pct")

    colors = ["#dc2626" if v < 0 else "#16a34a" for v in comp["green_change_pct"]]
    ax1.barh(comp["zone_name"], comp["green_change_pct"], color=colors, alpha=0.88)
    ax1.axvline(0, color="#374151", linewidth=1)
    ax1.set_title(f"Change in Urban Green Cover (%) by Dhaka Zone ({y_min} → {y_max})")
    ax1.set_xlabel("Green Cover Change (Percentage Points)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # Scatter of NDVI vs scene-normalized UHI anomaly across all zone-years
    p_clean = panel_df.dropna(subset=["mean_ndvi", "mean_lst_c"]).copy()
    p_clean["scene_anom_c"] = p_clean["mean_lst_c"] - p_clean.groupby("year")["mean_lst_c"].transform("mean")
    sc = ax2.scatter(
        p_clean["mean_ndvi"],
        p_clean["scene_anom_c"],
        c=p_clean["mean_ndbi"],
        cmap="inferno",
        s=52,
        alpha=0.85,
        edgecolor="black",
        linewidth=0.4,
    )
    if len(p_clean) >= 3:
        m, b = np.polyfit(p_clean["mean_ndvi"], p_clean["scene_anom_c"], 1)
        xs = np.linspace(float(p_clean["mean_ndvi"].min()), float(p_clean["mean_ndvi"].max()), 100)
        corr = float(np.corrcoef(p_clean["mean_ndvi"], p_clean["scene_anom_c"])[0, 1])
        ax2.plot(xs, m * xs + b, color="#0f172a", linestyle="--", linewidth=2, label=f"Slope={m:.1f} °C/NDVI (r={corr:.2f})")
        ax2.legend(loc="upper right")
    ax2.set_title("Physical Coupling: Vegetation (NDVI) vs Local UHI Anomaly (°C)")
    ax2.set_xlabel("Zone Mean NDVI (Greenness)")
    ax2.set_ylabel("Local LST Anomaly vs Dhaka Mean (°C)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    fig.colorbar(sc, ax=ax2, label="Built-Up Index (NDBI)")

    fig.savefig(fig2_path, dpi=200)
    plt.close(fig)
    saved_paths.append(fig2_path)

    # 3. ML Cross-Validation & Feature Importances
    fig3_path = out / "03_ml_validation_and_feature_importance.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), constrained_layout=True)

    oof = model_bundle["oof_predictions"]
    metrics = model_bundle["cv_metrics"]
    ax1.scatter(
        oof["mean_lst_c"],
        oof["oof_predicted_lst_c"],
        c=oof["year"],
        cmap="viridis",
        s=50,
        alpha=0.85,
        edgecolor="black",
        linewidth=0.4,
    )
    lo = float(min(oof["mean_lst_c"].min(), oof["oof_predicted_lst_c"].min())) - 0.5
    hi = float(max(oof["mean_lst_c"].max(), oof["oof_predicted_lst_c"].max())) + 0.5
    ax1.plot([lo, hi], [lo, hi], "r--", linewidth=1.8, label="1:1 Ideal Fit")
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_title(
        f"Leave-One-Year-Out CV: Observed vs Predicted LST\n"
        f"(R² = {metrics['r2']:.3f}, RMSE = {metrics['rmse_c']:.2f} °C, MAE = {metrics['mae_c']:.2f} °C)"
    )
    ax1.set_xlabel("Satellite Observed Zone Mean LST (°C)")
    ax1.set_ylabel("Out-of-Sample ML Predicted LST (°C)")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle="--", alpha=0.35)

    fi = model_bundle["feature_importances"].sort_values("importance", ascending=True)
    ax2.barh(fi["feature"], fi["importance"] * 100.0, color="#0284c7", alpha=0.9)
    ax2.set_title("Geospatial ML Permutation Feature Importance (%)")
    ax2.set_xlabel("Relative Importance (%)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.savefig(fig3_path, dpi=200)
    plt.close(fig)
    saved_paths.append(fig3_path)

    # 4. 2030 Forecast & +15% Urban Greening Cooling Simulator
    fig4_path = out / "04_2030_forecast_and_greening_cooling.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), constrained_layout=True)

    fc_sorted = forecast_df.sort_values("projected_lst_c", ascending=True)
    tier_colors = {
        "Critical Heat Risk": "#b91c1c",
        "High Heat Risk": "#ea580c",
        "Moderate Heat Risk": "#eab308",
        "Cool / Green Buffer": "#16a34a",
    }
    bar_c = [tier_colors.get(t, "#64748b") for t in fc_sorted["risk_tier"]]
    ax1.barh(fc_sorted["zone_name"], fc_sorted["projected_lst_c"], color=bar_c, alpha=0.9)
    ax1.set_xlim(float(fc_sorted["projected_lst_c"].min()) - 1.5, float(fc_sorted["projected_lst_c"].max()) + 1.0)
    ax1.set_title("2030 Projected Pre-Monsoon LST (°C) & Heat-Risk Tiers")
    ax1.set_xlabel("Projected Land Surface Temperature (°C)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    sim_sorted = sim_df.sort_values("delta_lst_c", ascending=False)
    ax2.barh(sim_sorted["zone_name"], sim_sorted["delta_lst_c"], color="#059669", alpha=0.9)
    ax2.axvline(0, color="#1f2937", linewidth=1)
    ax2.set_title("What-If Simulator: Cooling Effect of +15% Green Canopy (°C)")
    ax2.set_xlabel("Predicted Temperature Change ΔLST (°C)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.savefig(fig4_path, dpi=200)
    plt.close(fig)
    saved_paths.append(fig4_path)

    return saved_paths
