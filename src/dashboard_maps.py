"""Interactive Folium choropleth & GeoJSON tooltip map builders for Capital Dhaka."""

from __future__ import annotations

import branca.colormap as cm
import folium
import geopandas as gpd
import numpy as np
import pandas as pd


def _resolve_colormap(cmap_name: str, vmin: float, vmax: float) -> cm.LinearColormap:
    if abs(vmax - vmin) < 1e-6:
        vmin, vmax = vmin - 1.0, vmax + 1.0

    palettes = {
        "YlOrRd": ["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#bd0026"],
        "RdYlGn": ["#d73027", "#fc8d59", "#fee08b", "#91cf60", "#1a9850"],
        "Cooling": ["#00441b", "#1b7837", "#5aae61", "#a6dba0", "#f7f7f7"],
        "RdBu_r": ["#2166ac", "#67a9cf", "#f7f7f7", "#ef8a62", "#b2182b"],
    }
    colors = palettes.get(cmap_name, palettes["YlOrRd"])
    return cm.LinearColormap(colors=colors, vmin=vmin, vmax=vmax)


def build_dhaka_zone_map(
    zones_gdf: gpd.GeoDataFrame,
    metrics_df: pd.DataFrame,
    value_col: str = "mean_lst_c",
    legend_name: str = "Land Surface Temperature (°C)",
    cmap_name: str = "YlOrRd",
) -> folium.Map:
    """Create an interactive Folium map of Capital Dhaka's 14 zones with rich hover tooltips."""
    merged = zones_gdf.merge(
        metrics_df.drop(columns=["zone_name", "zone_name_bn", "zone_type", "centroid_lat", "centroid_lon", "area_km2"], errors="ignore"),
        on="zone_id",
        how="left",
    )

    for col in ["mean_lst_c", "green_cover_pct", "mean_ndvi", "builtup_pct", "uhi_intensity_c", value_col]:
        if col in merged.columns:
            merged[col] = merged[col].astype(float).round(3)

    vals = merged[value_col].dropna()
    vmin = float(vals.min()) if len(vals) else 0.0
    vmax = float(vals.max()) if len(vals) else 1.0
    colormap = _resolve_colormap(cmap_name, vmin, vmax)
    colormap.caption = legend_name

    fmap = folium.Map(
        location=[23.792, 90.412],
        zoom_start=11,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    tooltip_fields = ["zone_name", "zone_name_bn", "zone_type"]
    tooltip_aliases = ["Zone:", "অঞ্চল:", "Type:"]

    optional_fields = [
        (value_col, f"{legend_name}:"),
        ("mean_lst_c", "Mean LST (°C):"),
        ("green_cover_pct", "Green Cover (%):"),
        ("mean_ndvi", "Mean NDVI:"),
        ("builtup_pct", "Built-Up (%):"),
        ("uhi_intensity_c", "UHI Intensity (°C):"),
        ("delta_lst_c", "Simulated ΔLST (°C):"),
        ("projected_lst_c", "2030 Projected LST (°C):"),
        ("risk_tier", "Heat-Risk Tier:"),
    ]
    seen = set(tooltip_fields)
    for f_col, alias in optional_fields:
        if f_col in merged.columns and f_col not in seen:
            tooltip_fields.append(f_col)
            tooltip_aliases.append(alias)
            seen.add(f_col)

    def style_fn(feature: dict) -> dict:
        val = feature["properties"].get(value_col)
        fill = "#94a3b8" if (val is None or (isinstance(val, float) and np.isnan(val))) else colormap(val)
        return {
            "fillColor": fill,
            "color": "#0f172a",
            "weight": 1.6,
            "fillOpacity": 0.72,
        }

    def highlight_fn(_feature: dict) -> dict:
        return {
            "weight": 3.2,
            "color": "#111827",
            "fillOpacity": 0.88,
        }

    folium.GeoJson(
        merged.__geo_interface__,
        name="Capital Dhaka Zones",
        style_function=style_fn,
        highlight_function=highlight_fn,
        tooltip=folium.GeoJsonTooltip(
            fields=tooltip_fields,
            aliases=tooltip_aliases,
            localize=True,
            sticky=False,
            labels=True,
            style=(
                "background-color: #ffffff; color: #0f172a; font-family: sans-serif; "
                "font-size: 12px; padding: 8px; border-radius: 6px;"
            ),
        ),
    ).add_to(fmap)

    colormap.add_to(fmap)
    return fmap
