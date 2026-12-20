"""Landsat Collection 2 Level-2 scaling, spectral indices, QA masking, and zonal aggregation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import geopandas as gpd
from rasterio.features import geometry_mask
from affine import Affine


def scale_surface_reflectance(raw_dn: np.ndarray) -> np.ndarray:
    """Convert Landsat C2L2 Surface Reflectance uint16 DN to physical reflectance [0, 1]."""
    arr = raw_dn.astype(np.float32)
    sr = arr * 0.0000275 - 0.2
    sr = np.where(raw_dn == 0, np.nan, sr)
    return np.clip(sr, 0.0, 1.0)


def scale_lst_celsius(raw_st_b10: np.ndarray) -> np.ndarray:
    """Convert Landsat C2L2 ST_B10 uint16 DN to Land Surface Temperature in Celsius."""
    arr = raw_st_b10.astype(np.float32)
    kelvin = arr * 0.00341802 + 149.0
    celsius = kelvin - 273.15
    # Mask nodata (0) and unphysical thermal artifacts (< 5 C or > 68 C)
    valid = (raw_st_b10 > 0) & (celsius >= 5.0) & (celsius <= 68.0)
    return np.where(valid, celsius, np.nan)


def build_clear_land_and_water_masks(qa_pixel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Decode Landsat Collection 2 QA_PIXEL bitmask.

    Bits masked out for clear observations:
      Bit 0 (1): Fill
      Bit 1 (2): Dilated Cloud
      Bit 2 (4): Cirrus
      Bit 3 (8): Cloud
      Bit 4 (16): Cloud Shadow
      Bit 5 (32): Snow
    Water flag:
      Bit 7 (128): Water
    """
    cloud_or_fill_bits = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)
    clear_mask = (qa_pixel & cloud_or_fill_bits) == 0
    water_mask = clear_mask & ((qa_pixel & (1 << 7)) != 0)
    return clear_mask, water_mask


def _safe_norm_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        nd = np.where(np.abs(denom) > 1e-6, (a - b) / denom, np.nan)
    return np.clip(nd.astype(np.float32), -1.0, 1.0)


def compute_indices(
    green: np.ndarray,
    red: np.ndarray,
    nir: np.ndarray,
    swir1: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute NDVI (vegetation), NDBI (built-up concrete), and NDWI (surface water)."""
    return {
        "ndvi": _safe_norm_diff(nir, red),
        "ndbi": _safe_norm_diff(swir1, nir),
        "ndwi": _safe_norm_diff(green, nir),
    }


def compute_zonal_metrics(
    zones_gdf: gpd.GeoDataFrame,
    ndvi: np.ndarray,
    ndbi: np.ndarray,
    ndwi: np.ndarray,
    lst_c: np.ndarray,
    clear_mask: np.ndarray,
    water_mask: np.ndarray,
    transform: Affine,
    raster_crs: str | object,
    green_ndvi_threshold: float = 0.22,
    builtup_ndbi_threshold: float = 0.0,
) -> pd.DataFrame:
    """Aggregate terrestrial LST, NDVI, NDBI, NDWI, and land-cover fractions across Dhaka zones."""
    zones_proj = zones_gdf.to_crs(raster_crs)
    shape = ndvi.shape

    # Optical water detection fallback combined with QA water bit
    effective_water = water_mask | (clear_mask & np.isfinite(ndwi) & (ndwi > 0.12))
    clear_land = clear_mask & (~effective_water) & np.isfinite(ndvi) & np.isfinite(lst_c)

    rows = []
    for _, zrow in zones_proj.iterrows():
        inside = ~geometry_mask([zrow.geometry], out_shape=shape, transform=transform, invert=False)
        total_px = int(inside.sum())
        clear_px = int((inside & clear_mask).sum())
        water_px = int((inside & effective_water).sum())
        land_mask = inside & clear_land
        land_px = int(land_mask.sum())

        valid_fraction = (clear_px / total_px) if total_px > 0 else 0.0
        water_pct = (100.0 * water_px / clear_px) if clear_px > 0 else 0.0

        if land_px >= 5:
            z_lst = lst_c[land_mask]
            z_ndvi = ndvi[land_mask]
            z_ndbi = ndbi[land_mask]
            z_ndwi = ndwi[land_mask]

            mean_lst = float(np.nanmean(z_lst))
            p90_lst = float(np.nanpercentile(z_lst, 90))
            std_lst = float(np.nanstd(z_lst))
            mean_ndvi = float(np.nanmean(z_ndvi))
            green_pct = float(100.0 * np.mean(z_ndvi >= green_ndvi_threshold))
            mean_ndbi = float(np.nanmean(z_ndbi))
            builtup_pct = float(100.0 * np.mean(z_ndbi >= builtup_ndbi_threshold))
            mean_ndwi = float(np.nanmean(z_ndwi))
        else:
            mean_lst = p90_lst = std_lst = np.nan
            mean_ndvi = green_pct = mean_ndbi = builtup_pct = mean_ndwi = np.nan

        rows.append(
            {
                "zone_id": zrow["zone_id"],
                "zone_name": zrow["zone_name"],
                "zone_name_bn": zrow["zone_name_bn"],
                "zone_type": zrow["zone_type"],
                "centroid_lat": zrow["centroid_lat"],
                "centroid_lon": zrow["centroid_lon"],
                "area_km2": zrow.get("area_km2", np.nan),
                "mean_lst_c": mean_lst,
                "p90_lst_c": p90_lst,
                "std_lst_c": std_lst,
                "mean_ndvi": mean_ndvi,
                "green_cover_pct": green_pct,
                "mean_ndbi": mean_ndbi,
                "builtup_pct": builtup_pct,
                "mean_ndwi": mean_ndwi,
                "water_pct": water_pct,
                "valid_pixel_fraction": valid_fraction,
                "land_pixel_count": land_px,
            }
        )

    df = pd.DataFrame(rows)
    # Compute UHI intensity relative to the coolest/greenest reference quartile of Dhaka in that scene
    if df["mean_lst_c"].notna().sum() >= 3:
        green_ref_lst = float(df.nsmallest(3, "mean_lst_c")["mean_lst_c"].mean())
        city_mean_lst = float(df["mean_lst_c"].mean())
        df["uhi_intensity_c"] = df["mean_lst_c"] - green_ref_lst
        df["lst_anomaly_c"] = df["mean_lst_c"] - city_mean_lst
        # UTFVI = (LST - LST_mean) / LST (ecological thermal stress index)
        df["utfvi"] = (df["mean_lst_c"] - city_mean_lst) / df["mean_lst_c"]
    else:
        df["uhi_intensity_c"] = np.nan
        df["lst_anomaly_c"] = np.nan
        df["utfvi"] = np.nan

    return df
