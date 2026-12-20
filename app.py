"""Interactive Streamlit + Folium Dashboard: Capital Dhaka 10-Year UHI & Green Cover Analysis."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

from src.dashboard_maps import build_dhaka_zone_map
from src.dhaka_zones import get_dhaka_zones_gdf
from src.ml_model import forecast_zones_to_year, simulate_greening_intervention, train_uhi_model

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data" / "processed"
FIG_DIR = ROOT_DIR / "outputs" / "figures"

st.set_page_config(
    page_title="Dhaka Urban Heat Island & Green Cover ML",
    page_icon="🌿",
    layout="wide",
)


@st.cache_data
def load_project_data():
    zones_gdf = get_dhaka_zones_gdf()
    panel_df = pd.read_csv(DATA_DIR / "dhaka_uhi_10yr_panel.csv")
    manifest_df = pd.read_csv(DATA_DIR / "stac_scene_manifest.csv")
    forecast_df = pd.read_csv(DATA_DIR / "dhaka_2030_forecast.csv")
    with open(DATA_DIR / "ml_metrics_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    return zones_gdf, panel_df, manifest_df, forecast_df, summary


@st.cache_resource
def load_ml_bundle(panel_df: pd.DataFrame):
    bundle_path = DATA_DIR / "uhi_ml_bundle.joblib"
    if bundle_path.exists():
        try:
            return joblib.load(bundle_path)
        except Exception:
            pass
    return train_uhi_model(panel_df)


def main() -> None:
    st.title("🌿 Capital Dhaka: 10-Year Urban Heat Island & Green Cover Geospatial ML")
    st.caption(
        "Real USGS Landsat 8 & 9 Collection 2 Level-2 Satellite Analysis (2015–2025) • "
        "14 Dhaka Metropolitan Zones • Leave-One-Year-Out Geospatial ML & 2030 Heat-Risk Simulator"
    )

    if not (DATA_DIR / "dhaka_uhi_10yr_panel.csv").exists():
        st.error("Processed dataset not found. Please run `python run_pipeline.py` first.")
        st.stop()

    zones_gdf, panel_df, manifest_df, forecast_df, summary = load_project_data()
    model_bundle = load_ml_bundle(panel_df)

    years = sorted(panel_df["year"].unique().tolist())
    latest_yr = max(years)

    # Top KPI strip
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Landsat 8/9 Scenes Analyzed",
        f"{summary['num_years']} Years ({summary['start_year']}–{summary['end_year']})",
        f"{summary['num_zones']} Dhaka Zones",
    )
    c2.metric(
        f"Hottest Zone ({latest_yr})",
        summary["hottest_zone_2025"],
        f"{summary['hottest_lst_2025_c']:.1f} °C (Spread: +{summary['uhi_spread_2025_c']:.1f} °C)",
        delta_color="inverse",
    )
    c3.metric(
        "Geospatial ML CV R²",
        f"{summary['cv_metrics']['r2']:.3f}",
        f"RMSE: {summary['cv_metrics']['rmse_c']:.2f} °C (Leave-1-Yr-Out)",
    )
    c4.metric(
        "+15% Green Canopy Effect",
        f"{summary['avg_cooling_15pct_greening_c']:.2f} °C Avg",
        f"Up to {summary['max_cooling_15pct_greening_c']:.2f} °C peak cooling",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🗺️ Interactive Dhaka Satellite Map",
            "🌳 What-If Greening Simulator",
            "📈 10-Year Zone Trends & Rasters",
            "🔮 2030 Forecast & ML Diagnostics",
        ]
    )

    with tab1:
        col_ctrl, col_map = st.columns([1, 2.6])
        with col_ctrl:
            selected_year = st.select_slider("Select Satellite Observation Year", options=years, value=latest_yr)
            metric_choice = st.radio(
                "Map Layer Metric",
                options=[
                    ("mean_lst_c", "Land Surface Temperature (°C)", "YlOrRd"),
                    ("uhi_intensity_c", "UHI Intensity vs Coolest Sink (°C)", "YlOrRd"),
                    ("green_cover_pct", "Green Vegetation Cover (%)", "RdYlGn"),
                    ("mean_ndvi", "Mean Vegetation Index (NDVI)", "RdYlGn"),
                    ("builtup_pct", "Impervious Built-Up Cover (%)", "YlOrRd"),
                ],
                format_func=lambda x: x[1],
            )
            scene_row = manifest_df[manifest_df["year"] == selected_year].iloc[0]
            st.info(
                f"**Scene ID:** `{scene_row['scene_id']}`\n\n"
                f"**Date:** `{scene_row['date']}`\n\n"
                f"**Dhaka Clear-Sky Pixels:** `{scene_row['dhaka_clear_fraction']*100:.1f}%`"
            )

        yr_df = panel_df[panel_df["year"] == selected_year].copy()
        with col_map:
            fmap = build_dhaka_zone_map(
                zones_gdf=zones_gdf,
                metrics_df=yr_df,
                value_col=metric_choice[0],
                legend_name=metric_choice[1],
                cmap_name=metric_choice[2],
            )
            st_folium(fmap, width=None, height=500, returned_objects=[])

        st.subheader(f"Zone-by-Zone Satellite Metrics ({selected_year})")
        disp_cols = [
            "zone_id",
            "zone_name",
            "zone_name_bn",
            "mean_lst_c",
            "uhi_intensity_c",
            "green_cover_pct",
            "mean_ndvi",
            "builtup_pct",
            "water_pct",
        ]
        st.dataframe(
            yr_df[disp_cols].sort_values("mean_lst_c", ascending=False).round(3),
            width="stretch",
            hide_index=True,
        )

    with tab2:
        st.subheader("🌳 Counterfactual Urban Tree-Planting & Wetland Restoration Simulator")
        st.markdown(
            "Use the sliders below to simulate increasing urban tree canopy / rooftop gardens and restoring "
            "urban waterbodies across Capital Dhaka's 14 zones using the trained Geospatial ML model."
        )
        s_col1, s_col2 = st.columns(2)
        green_add = s_col1.slider("Increase Green Canopy Cover (+ percentage points)", 0.0, 35.0, 15.0, 2.5)
        water_add = s_col2.slider("Restore Lakes / Wetlands (+ percentage points)", 0.0, 10.0, 2.0, 1.0)

        latest_df = panel_df[panel_df["year"] == latest_yr].copy()
        sim_df = simulate_greening_intervention(
            model_bundle,
            latest_df,
            green_increase_pct=green_add,
            water_restore_pct=water_add,
        )

        m_col, chart_col = st.columns([1.35, 1.25])
        with m_col:
            sim_map = build_dhaka_zone_map(
                zones_gdf=zones_gdf,
                metrics_df=sim_df,
                value_col="delta_lst_c",
                legend_name="Predicted Temperature Change ΔLST (°C)",
                cmap_name="Cooling",
            )
            st_folium(sim_map, width=None, height=460, returned_objects=[])

        with chart_col:
            fig_sim = px.bar(
                sim_df.sort_values("delta_lst_c", ascending=False),
                x="delta_lst_c",
                y="zone_name",
                orientation="h",
                color="delta_lst_c",
                color_continuous_scale="Tealgrn_r",
                labels={"delta_lst_c": "ΔLST Cooling (°C)", "zone_name": "Dhaka Zone"},
                title=f"Predicted Surface Cooling from +{green_add:.1f}% Greening & +{water_add:.1f}% Water",
            )
            fig_sim.update_layout(height=460, coloraxis_showscale=False)
            st.plotly_chart(fig_sim, width="stretch")

    with tab3:
        st.subheader("10-Year Multi-Zone Trajectory & Satellite Raster Comparison")
        default_zones = [
            "Tejgaon Industrial & Karwan Bazar",
            "Bashundhara & Badda North",
            "Purbachal & Khilkhet East",
            "Mirpur West & Botanical Garden",
            "Old Dhaka (Lalbagh & Kotwali)",
        ]
        chosen_zones = st.multiselect(
            "Compare Dhaka Zones Over Time",
            options=sorted(panel_df["zone_name"].unique().tolist()),
            default=default_zones,
        )
        sub_df = panel_df[panel_df["zone_name"].isin(chosen_zones)].copy()
        sub_df["lst_anomaly_vs_city_c"] = sub_df["mean_lst_c"] - panel_df.groupby("year")["mean_lst_c"].transform("mean")

        tc1, tc2 = st.columns(2)
        with tc1:
            fig_uhi = px.line(
                sub_df,
                x="year",
                y="uhi_intensity_c",
                color="zone_name",
                markers=True,
                title="UHI Intensity Above Coolest Dhaka Green Sink (°C)",
                labels={"uhi_intensity_c": "UHI Intensity (°C)", "year": "Year"},
            )
            st.plotly_chart(fig_uhi, width="stretch")
        with tc2:
            fig_ndvi = px.line(
                sub_df,
                x="year",
                y="mean_ndvi",
                color="zone_name",
                markers=True,
                title="Zone Mean Vegetation Index (NDVI) Over Time",
                labels={"mean_ndvi": "Mean NDVI", "year": "Year"},
            )
            st.plotly_chart(fig_ndvi, width="stretch")

        raster_png = FIG_DIR / "01_dhaka_satellite_comparison_maps.png"
        if raster_png.exists():
            st.image(str(raster_png), caption="30m USGS Landsat 8/9 Pixel-Level NDVI & LST Shift Across Capital Dhaka", width="stretch")

    with tab4:
        st.subheader("🔮 2030 Projected Heat-Risk Ranking & Geospatial ML Diagnostics")
        fc_map_col, fc_tbl_col = st.columns([1.25, 1.35])
        with fc_map_col:
            fc_for_map = forecast_df.rename(columns={"latest_ndvi": "mean_ndvi", "latest_green_cover_pct": "green_cover_pct"})
            fmap_2030 = build_dhaka_zone_map(
                zones_gdf=zones_gdf,
                metrics_df=fc_for_map,
                value_col="projected_lst_c",
                legend_name="2030 Projected Pre-Monsoon LST (°C)",
                cmap_name="YlOrRd",
            )
            st_folium(fmap_2030, width=None, height=450, returned_objects=[])
        with fc_tbl_col:
            st.dataframe(
                forecast_df[
                    [
                        "zone_name",
                        "latest_green_cover_pct",
                        "projected_green_cover_pct",
                        "latest_lst_c",
                        "projected_lst_c",
                        "lst_change_vs_latest_c",
                        "risk_tier",
                    ]
                ],
                width="stretch",
                hide_index=True,
                height=450,
            )

        d1, d2 = st.columns(2)
        if (FIG_DIR / "03_ml_validation_and_feature_importance.png").exists():
            d1.image(str(FIG_DIR / "03_ml_validation_and_feature_importance.png"), width="stretch")
        if (FIG_DIR / "04_2030_forecast_and_greening_cooling.png").exists():
            d2.image(str(FIG_DIR / "04_2030_forecast_and_greening_cooling.png"), width="stretch")


if __name__ == "__main__":
    main()
