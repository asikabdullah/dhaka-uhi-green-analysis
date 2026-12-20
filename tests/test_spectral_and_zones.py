import numpy as np
import pytest
from rasterio.transform import from_bounds


def test_scale_landsat_sr_and_nodata():
    from src.spectral import scale_surface_reflectance

    # Landsat C2L2 SR formula: DN * 0.0000275 - 0.2
    # DN = 10909 -> ~0.1000, DN = 18182 -> ~0.3000, DN = 0 -> NaN (nodata)
    raw = np.array([[0, 10909], [18182, 65000]], dtype=np.uint16)
    sr = scale_surface_reflectance(raw)

    assert np.isnan(sr[0, 0])
    assert pytest.approx(sr[0, 1], abs=1e-3) == 0.10
    assert pytest.approx(sr[1, 0], abs=1e-3) == 0.30
    assert sr[1, 1] <= 1.0


def test_scale_landsat_lst_celsius():
    from src.spectral import scale_lst_celsius

    # Landsat C2L2 ST_B10 formula: DN * 0.00341802 + 149.0 (Kelvin) - 273.15 (Celsius)
    # For 35.0 C -> 308.15 K -> (308.15 - 149.0) / 0.00341802 = 46562
    raw = np.array([[0, 46562]], dtype=np.uint16)
    lst_c = scale_lst_celsius(raw)

    assert np.isnan(lst_c[0, 0])
    assert pytest.approx(lst_c[0, 1], abs=0.05) == 35.0


def test_qa_pixel_cloud_mask():
    from src.spectral import build_clear_land_and_water_masks

    # Bit 0=fill(1), Bit 3=cloud(8), Bit 4=shadow(16), Bit 7=water(128)
    # Clear land pixel in Landsat C2 QA_PIXEL typically has bit 6 set (64 = clear) -> 21824
    # Cloud pixel -> bit 3 set (e.g. 21824 | 8 = 21832)
    # Water pixel (clear) -> bit 7 set (e.g. 21824 | 128 = 21952)
    qa = np.array([[21824, 21832], [21952, 1]], dtype=np.uint16)
    clear_mask, water_mask = build_clear_land_and_water_masks(qa)

    assert clear_mask[0, 0] == True
    assert clear_mask[0, 1] == False  # cloud masked out
    assert clear_mask[1, 0] == True   # clear water is optically clear
    assert clear_mask[1, 1] == False  # fill masked out
    assert water_mask[1, 0] == True
    assert water_mask[0, 0] == False


def test_compute_spectral_indices():
    from src.spectral import compute_indices

    green = np.array([[0.08, 0.12]], dtype=np.float32)
    red = np.array([[0.05, 0.20]], dtype=np.float32)
    nir = np.array([[0.35, 0.22]], dtype=np.float32)
    swir1 = np.array([[0.15, 0.32]], dtype=np.float32)

    idx = compute_indices(green=green, red=red, nir=nir, swir1=swir1)
    # Vegetated pixel [0,0]: NDVI = (0.35 - 0.05)/(0.40) = 0.75, NDBI = (0.15 - 0.35)/0.50 = -0.40
    assert pytest.approx(idx["ndvi"][0, 0], abs=1e-4) == 0.75
    assert pytest.approx(idx["ndbi"][0, 0], abs=1e-4) == -0.40
    # Built-up pixel [0,1]: NDVI = 0.02/0.42 = 0.0476, NDBI = 0.10/0.54 = 0.1852
    assert idx["ndvi"][0, 1] < 0.10
    assert idx["ndbi"][0, 1] > 0.15


def test_dhaka_zones_geodataframe_and_zonal_stats():
    from src.dhaka_zones import get_dhaka_zones_gdf
    from src.spectral import compute_zonal_metrics

    gdf = get_dhaka_zones_gdf()
    assert len(gdf) >= 12
    assert gdf.crs.to_epsg() == 4326
    assert gdf.geometry.is_valid.all()
    assert {"zone_id", "zone_name", "zone_name_bn", "zone_type"}.issubset(set(gdf.columns))

    # Synthetic 100x100 raster covering Dhaka bbox (90.32, 23.68, 90.52, 23.90)
    west, south, east, north = 90.32, 23.68, 90.52, 23.90
    h, w = 120, 120
    transform = from_bounds(west, south, east, north, w, h)

    ndvi = np.full((h, w), 0.28, dtype=np.float32)
    ndbi = np.full((h, w), 0.05, dtype=np.float32)
    ndwi = np.full((h, w), -0.15, dtype=np.float32)
    lst_c = np.full((h, w), 34.5, dtype=np.float32)
    clear_mask = np.ones((h, w), dtype=bool)
    water_mask = np.zeros((h, w), dtype=bool)

    stats_df = compute_zonal_metrics(
        zones_gdf=gdf,
        ndvi=ndvi,
        ndbi=ndbi,
        ndwi=ndwi,
        lst_c=lst_c,
        clear_mask=clear_mask,
        water_mask=water_mask,
        transform=transform,
        raster_crs="EPSG:4326",
    )

    assert len(stats_df) == len(gdf)
    assert pytest.approx(stats_df["mean_lst_c"].mean(), abs=1e-2) == 34.5
    assert pytest.approx(stats_df["mean_ndvi"].mean(), abs=1e-2) == 0.28
    assert (stats_df["green_cover_pct"] > 95.0).all()
