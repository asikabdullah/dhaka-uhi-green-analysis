import folium

from src.dhaka_zones import get_dhaka_zones_gdf


def test_build_dhaka_interactive_folium_map():
    from src.dashboard_maps import build_dhaka_zone_map

    zones_gdf = get_dhaka_zones_gdf()
    metrics_df = zones_gdf[["zone_id", "zone_name", "zone_name_bn", "zone_type"]].copy()
    metrics_df["mean_lst_c"] = 34.5
    metrics_df["green_cover_pct"] = 22.0
    metrics_df["mean_ndvi"] = 0.21
    metrics_df["builtup_pct"] = 64.0
    metrics_df["uhi_intensity_c"] = 2.4

    fmap = build_dhaka_zone_map(
        zones_gdf=zones_gdf,
        metrics_df=metrics_df,
        value_col="mean_lst_c",
        legend_name="Land Surface Temperature (°C)",
        cmap_name="YlOrRd",
    )

    assert isinstance(fmap, folium.Map)
    html = fmap.get_root().render()
    assert "Tejgaon Industrial" in html
    assert "Purbachal" in html
    assert "Land Surface Temperature" in html
