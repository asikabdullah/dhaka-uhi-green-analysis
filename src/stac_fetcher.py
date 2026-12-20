"""Zero-key STAC fetcher for real USGS Landsat 8/9 Collection 2 Level-2 scenes over Capital Dhaka."""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
from typing import Any

# Speed up remote Cloud-Optimized GeoTIFF HTTP range reads in GDAL/Rasterio
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".TIF,.tif")
os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")
os.environ.setdefault("GDAL_HTTP_MULTIPLEX", "YES")

import numpy as np
import pandas as pd
import planetary_computer
import pystac_client
import rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.windows import from_bounds as window_from_bounds

from src.dhaka_zones import DHAKA_BBOX_WGS84, get_dhaka_zones_gdf
from src.spectral import (
    build_clear_land_and_water_masks,
    compute_indices,
    compute_zonal_metrics,
    scale_lst_celsius,
    scale_surface_reflectance,
)

PLANETARY_COMPUTER_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
EARTH_SEARCH_STAC = "https://earth-search.aws.element84.com/v1"

BAND_CANDIDATES: dict[str, list[str]] = {
    "green": ["green", "SR_B3", "B03"],
    "red": ["red", "SR_B4", "B04"],
    "nir": ["nir08", "SR_B5", "B05"],
    "swir1": ["swir16", "SR_B6", "B06"],
    "lst": ["lwir11", "ST_B10", "B10"],
    "qa_pixel": ["qa_pixel", "QA_PIXEL"],
}


def _bbox_contains(outer: list[float] | tuple[float, ...], inner: tuple[float, float, float, float]) -> bool:
    if not outer or len(outer) < 4:
        return False
    # Allow tiny 0.01 deg margin
    return (
        outer[0] <= inner[0] + 0.01
        and outer[1] <= inner[1] + 0.01
        and outer[2] >= inner[2] - 0.01
        and outer[3] >= inner[3] - 0.01
    )


def select_best_scene_metadata(
    candidates: list[dict[str, Any]],
    dhaka_bbox: tuple[float, float, float, float] = DHAKA_BBOX_WGS84,
    max_cloud_cover: float = 35.0,
) -> dict[str, Any] | None:
    """Rank candidate Landsat 8/9 scenes and return the best full-coverage low-cloud scene over Dhaka."""
    scored: list[tuple[float, dict[str, Any]]] = []
    for c in candidates:
        cloud = float(c.get("cloud_cover", 100.0))
        if cloud > max_cloud_cover:
            continue

        full_cov = _bbox_contains(c.get("bbox", []), dhaka_bbox)
        is_primary_tile = str(c.get("wrs_path", "")).zfill(3) == "137" and str(c.get("wrs_row", "")).zfill(3) == "044"
        if not full_cov and not is_primary_tile:
            continue

        # Prefer pre-monsoon thermal peak months (March/April, DOY ~ 60..115) for seasonal consistency
        dt_str = str(c.get("datetime", ""))
        doy_penalty = 0.0
        if dt_str:
            try:
                dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
                doy = dt.timetuple().tm_yday
                winter_penalty = 25.0 if doy < 60 else 0.0
                doy_penalty = winter_penalty + abs(doy - 85) * 0.15
            except ValueError:
                doy_penalty = 2.0

        tile_bonus = -5.0 if (full_cov and is_primary_tile) else (0.0 if full_cov else 8.0)
        score = cloud + doy_penalty + tile_bonus
        scored.append((score, c))

    if not scored:
        return None
    scored.sort(key=lambda x: x[0])
    return scored[0][1]


def read_bbox_window(
    href: str,
    bbox_wgs84: tuple[float, float, float, float] = DHAKA_BBOX_WGS84,
    out_shape: tuple[int, int] | None = None,
    resampling: Resampling = Resampling.bilinear,
) -> tuple[np.ndarray, Affine, Any]:
    """Read only the Dhaka bounding-box window from a local or Cloud-Optimized GeoTIFF (COG)."""
    west, south, east, north = bbox_wgs84
    with rasterio.open(href) as src:
        if src.crs and src.crs.to_epsg() != 4326:
            transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            xs, ys = transformer.transform(
                [west, east, west, east],
                [south, south, north, north],
            )
            left, bottom, right, top = min(xs), min(ys), max(xs), max(ys)
        else:
            left, bottom, right, top = west, south, east, north

        win = window_from_bounds(left, bottom, right, top, transform=src.transform)
        win = win.round_offsets().round_lengths()
        data = src.read(
            1,
            window=win,
            out_shape=out_shape,
            resampling=resampling,
            boundless=True,
            fill_value=0,
        )
        win_transform = src.window_transform(win)
        if out_shape is not None and (out_shape[0] != int(win.height) or out_shape[1] != int(win.width)):
            scale_x = win.width / out_shape[1]
            scale_y = win.height / out_shape[0]
            win_transform = win_transform * Affine.scale(scale_x, scale_y)
        return data, win_transform, src.crs


def _resolve_asset_href(item: Any, band_key: str) -> str:
    for candidate in BAND_CANDIDATES[band_key]:
        if candidate in item.assets:
            return item.assets[candidate].href
    raise KeyError(f"Could not find asset for {band_key} in item {item.id}; available={list(item.assets.keys())}")


def _search_year_candidates(year: int, dhaka_bbox: tuple[float, float, float, float]) -> list[Any]:
    """Query Planetary Computer (with Earth Search fallback) for dry/pre-monsoon Landsat 8/9 scenes."""
    date_range = f"{year}-01-20/{year}-05-20"
    for url, sign_fn in [
        (PLANETARY_COMPUTER_STAC, planetary_computer.sign_inplace),
        (EARTH_SEARCH_STAC, None),
    ]:
        try:
            catalog = pystac_client.Client.open(url, modifier=sign_fn)
            search = catalog.search(
                collections=["landsat-c2-l2"],
                bbox=list(dhaka_bbox),
                datetime=date_range,
                query={
                    "eo:cloud_cover": {"lt": 40},
                    "platform": {"in": ["landsat-8", "landsat-9"]},
                },
            )
            items = list(search.items())
            if items:
                return items
        except Exception:
            continue
    return []


def fetch_dhaka_year_snapshot(
    year: int,
    dhaka_bbox: tuple[float, float, float, float] = DHAKA_BBOX_WGS84,
    min_dhaka_clear_fraction: float = 0.78,
) -> dict[str, Any]:
    """
    Fetch the cleanest dry/pre-monsoon Landsat 8/9 C2L2 windowed scene over Capital Dhaka for `year`.
    Inspects Dhaka's actual QA_PIXEL clear fraction before reading optical/thermal bands.
    """
    items = _search_year_candidates(year, dhaka_bbox)
    if not items:
        raise RuntimeError(f"No Landsat 8/9 STAC items found over Dhaka for year {year}")

    meta_map: dict[str, Any] = {}
    meta_list: list[dict[str, Any]] = []
    for it in items:
        props = it.properties
        m = {
            "id": it.id,
            "datetime": props.get("datetime", ""),
            "cloud_cover": float(props.get("eo:cloud_cover", 100.0)),
            "wrs_path": str(props.get("landsat:wrs_path", "")),
            "wrs_row": str(props.get("landsat:wrs_row", "")),
            "platform": str(props.get("platform", "")),
            "bbox": list(it.bbox) if it.bbox else [],
        }
        meta_map[it.id] = (it, m)
        meta_list.append(m)

    # Sort candidates using the same ranking logic and test top up to 5 over Dhaka's actual QA_PIXEL window
    remaining = list(meta_list)
    ranked: list[dict[str, Any]] = []
    while remaining and len(ranked) < 6:
        best = select_best_scene_metadata(remaining, dhaka_bbox=dhaka_bbox, max_cloud_cover=40.0)
        if best is None:
            break
        ranked.append(best)
        remaining = [r for r in remaining if r["id"] != best["id"]]

    if not ranked:
        raise RuntimeError(f"No full-coverage Landsat 8/9 scenes over Dhaka in {year}")

    best_trial: dict[str, Any] | None = None
    best_clear_frac = -1.0

    for cand_meta in ranked:
        item, meta = meta_map[cand_meta["id"]]
        qa_href = _resolve_asset_href(item, "qa_pixel")
        qa_raw, win_transform, crs = read_bbox_window(
            qa_href,
            bbox_wgs84=dhaka_bbox,
            resampling=Resampling.nearest,
        )
        clear_mask, water_mask = build_clear_land_and_water_masks(qa_raw)
        dhaka_clear_frac = float(clear_mask.mean())

        if dhaka_clear_frac > best_clear_frac:
            best_clear_frac = dhaka_clear_frac
            best_trial = {
                "item": item,
                "meta": meta,
                "qa_raw": qa_raw,
                "clear_mask": clear_mask,
                "water_mask": water_mask,
                "transform": win_transform,
                "crs": crs,
                "dhaka_clear_fraction": dhaka_clear_frac,
            }
        if dhaka_clear_frac >= min_dhaka_clear_fraction:
            break

    assert best_trial is not None
    item = best_trial["item"]
    target_shape = best_trial["qa_raw"].shape

    green_dn, _, _ = read_bbox_window(_resolve_asset_href(item, "green"), dhaka_bbox, out_shape=target_shape)
    red_dn, _, _ = read_bbox_window(_resolve_asset_href(item, "red"), dhaka_bbox, out_shape=target_shape)
    nir_dn, _, _ = read_bbox_window(_resolve_asset_href(item, "nir"), dhaka_bbox, out_shape=target_shape)
    swir1_dn, _, _ = read_bbox_window(_resolve_asset_href(item, "swir1"), dhaka_bbox, out_shape=target_shape)
    lst_dn, _, _ = read_bbox_window(_resolve_asset_href(item, "lst"), dhaka_bbox, out_shape=target_shape)

    green = scale_surface_reflectance(green_dn)
    red = scale_surface_reflectance(red_dn)
    nir = scale_surface_reflectance(nir_dn)
    swir1 = scale_surface_reflectance(swir1_dn)
    lst_c = scale_lst_celsius(lst_dn)
    indices = compute_indices(green=green, red=red, nir=nir, swir1=swir1)

    dt_str = best_trial["meta"]["datetime"]
    dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))

    return {
        "year": year,
        "scene_id": item.id,
        "datetime": dt_str,
        "date": dt.strftime("%Y-%m-%d"),
        "day_of_year": dt.timetuple().tm_yday,
        "platform": best_trial["meta"]["platform"],
        "scene_cloud_cover": best_trial["meta"]["cloud_cover"],
        "dhaka_clear_fraction": round(best_trial["dhaka_clear_fraction"], 4),
        "ndvi": indices["ndvi"],
        "ndbi": indices["ndbi"],
        "ndwi": indices["ndwi"],
        "lst_c": lst_c,
        "clear_mask": best_trial["clear_mask"],
        "water_mask": best_trial["water_mask"],
        "transform": best_trial["transform"],
        "crs": best_trial["crs"],
    }


def run_dhaka_10yr_ingestion(
    out_dir: str | Path,
    start_year: int = 2015,
    end_year: int = 2025,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Download and process 10+ years (2015-2025) of real Landsat 8/9 imagery over Capital Dhaka,
    caching annual raster snapshots (.npz + endpoint GeoTIFFs) and zonal time-series CSVs.
    """
    base = Path(out_dir)
    rasters_dir = base / "rasters"
    rasters_dir.mkdir(parents=True, exist_ok=True)

    zones_gdf = get_dhaka_zones_gdf()
    zones_gdf.to_file(base / "dhaka_zones.geojson", driver="GeoJSON")

    all_zonal: list[pd.DataFrame] = []
    manifest_rows: list[dict[str, Any]] = []

    for yr in range(start_year, end_year + 1):
        npz_path = rasters_dir / f"dhaka_{yr}.npz"
        snap: dict[str, Any] | None = None
        if npz_path.exists():
            cached = np.load(npz_path, allow_pickle=False)
            cached_date = str(cached["date"])
            cached_dt = datetime.strptime(cached_date, "%Y-%m-%d")
            if cached_dt.month >= 3:
                tv = cached["transform"]
                snap = {
                    "year": yr,
                    "scene_id": str(cached["scene_id"]),
                    "datetime": f"{cached_date}T04:32:00Z",
                    "date": cached_date,
                    "day_of_year": cached_dt.timetuple().tm_yday,
                    "platform": "landsat-8" if "LC08" in str(cached["scene_id"]) else "landsat-9",
                    "scene_cloud_cover": 0.0,
                    "dhaka_clear_fraction": round(float(cached["clear_mask"].astype(bool).mean()), 4),
                    "ndvi": cached["ndvi"],
                    "ndbi": cached["ndbi"],
                    "ndwi": cached["ndwi"],
                    "lst_c": cached["lst_c"],
                    "clear_mask": cached["clear_mask"].astype(bool),
                    "water_mask": cached["water_mask"].astype(bool),
                    "transform": Affine(tv[0], tv[1], tv[2], tv[3], tv[4], tv[5]),
                    "crs": rasterio.crs.CRS.from_string(str(cached["crs"])),
                }

        if snap is None:
            snap = fetch_dhaka_year_snapshot(yr)
        t = snap["transform"]
        crs_str = snap["crs"].to_string()

        # Save fast compressed array bundle for dashboard & map comparison
        np.savez_compressed(
            rasters_dir / f"dhaka_{yr}.npz",
            ndvi=snap["ndvi"].astype(np.float32),
            ndbi=snap["ndbi"].astype(np.float32),
            ndwi=snap["ndwi"].astype(np.float32),
            lst_c=snap["lst_c"].astype(np.float32),
            clear_mask=snap["clear_mask"].astype(np.uint8),
            water_mask=snap["water_mask"].astype(np.uint8),
            transform=np.array([t.a, t.b, t.c, t.d, t.e, t.f], dtype=np.float64),
            crs=np.array(crs_str),
            scene_id=np.array(snap["scene_id"]),
            date=np.array(snap["date"]),
        )

        # Export multi-band GeoTIFF for baseline & latest endpoints
        if yr in (start_year, end_year):
            tif_path = rasters_dir / f"dhaka_landsat_indices_{yr}.tif"
            h, w = snap["ndvi"].shape
            with rasterio.open(
                tif_path,
                "w",
                driver="GTiff",
                height=h,
                width=w,
                count=4,
                dtype="float32",
                crs=snap["crs"],
                transform=t,
                compress="deflate",
            ) as dst:
                dst.write(snap["lst_c"].astype(np.float32), 1)
                dst.set_band_description(1, "LST_Celsius")
                dst.write(snap["ndvi"].astype(np.float32), 2)
                dst.set_band_description(2, "NDVI")
                dst.write(snap["ndbi"].astype(np.float32), 3)
                dst.set_band_description(3, "NDBI")
                dst.write(snap["ndwi"].astype(np.float32), 4)
                dst.set_band_description(4, "NDWI")

        zdf = compute_zonal_metrics(
            zones_gdf=zones_gdf,
            ndvi=snap["ndvi"],
            ndbi=snap["ndbi"],
            ndwi=snap["ndwi"],
            lst_c=snap["lst_c"],
            clear_mask=snap["clear_mask"],
            water_mask=snap["water_mask"],
            transform=t,
            raster_crs=snap["crs"],
        )
        zdf.insert(0, "year", yr)
        zdf.insert(1, "date", snap["date"])
        zdf.insert(2, "day_of_year", snap["day_of_year"])
        zdf.insert(3, "scene_id", snap["scene_id"])
        all_zonal.append(zdf)

        manifest_rows.append(
            {
                "year": yr,
                "date": snap["date"],
                "day_of_year": snap["day_of_year"],
                "scene_id": snap["scene_id"],
                "platform": snap["platform"],
                "scene_cloud_cover_pct": snap["scene_cloud_cover"],
                "dhaka_clear_fraction": snap["dhaka_clear_fraction"],
                "city_mean_lst_c": round(float(zdf["mean_lst_c"].mean()), 2),
                "city_mean_ndvi": round(float(zdf["mean_ndvi"].mean()), 4),
                "city_green_cover_pct": round(float(zdf["green_cover_pct"].mean()), 2),
            }
        )
        print(
            f"[{yr}] {snap['date']} | {snap['scene_id']} | "
            f"Dhaka clear={snap['dhaka_clear_fraction']*100:.1f}% | "
            f"Mean LST={zdf['mean_lst_c'].mean():.2f} C | "
            f"Green={zdf['green_cover_pct'].mean():.1f}%",
            flush=True,
        )

    panel_df = pd.concat(all_zonal, ignore_index=True)
    manifest_df = pd.DataFrame(manifest_rows)

    panel_df.to_csv(base / "dhaka_uhi_10yr_panel.csv", index=False)
    manifest_df.to_csv(base / "stac_scene_manifest.csv", index=False)
    return panel_df, manifest_df
