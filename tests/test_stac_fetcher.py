import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_bounds


def test_select_best_landsat_scene_prefers_low_cloud_dhaka_tile():
    from src.stac_fetcher import select_best_scene_metadata

    candidates = [
        {
            "id": "LC08_137043_20200320",
            "datetime": "2020-03-20T04:32:00Z",
            "cloud_cover": 2.0,
            "wrs_path": "137",
            "wrs_row": "043",  # North of Dhaka (partial overlap)
            "bbox": [89.8, 24.1, 91.9, 26.0],
        },
        {
            "id": "LC08_137044_20200405",
            "datetime": "2020-04-05T04:32:10Z",
            "cloud_cover": 4.5,
            "wrs_path": "137",
            "wrs_row": "044",  # Primary Dhaka WRS-2 scene!
            "bbox": [89.5, 22.8, 91.6, 24.9],
        },
        {
            "id": "LC08_137044_20200421",
            "datetime": "2020-04-21T04:32:15Z",
            "cloud_cover": 38.0,
            "wrs_path": "137",
            "wrs_row": "044",
            "bbox": [89.5, 22.8, 91.6, 24.9],
        },
    ]

    chosen = select_best_scene_metadata(candidates, dhaka_bbox=(90.33, 23.69, 90.51, 23.90))
    assert chosen is not None
    assert chosen["id"] == "LC08_137044_20200405"


def test_select_best_scene_prefers_march_premonsoon_over_february_winter():
    from src.stac_fetcher import select_best_scene_metadata

    candidates = [
        {
            "id": "LC08_137044_20160216",
            "datetime": "2016-02-16T04:32:00Z",
            "cloud_cover": 0.1,
            "wrs_path": "137",
            "wrs_row": "044",
            "bbox": [89.5, 22.8, 91.6, 24.9],
        },
        {
            "id": "LC08_137044_20160303",
            "datetime": "2016-03-03T04:32:00Z",
            "cloud_cover": 10.89,
            "wrs_path": "137",
            "wrs_row": "044",
            "bbox": [89.5, 22.8, 91.6, 24.9],
        },
    ]

    chosen = select_best_scene_metadata(candidates, dhaka_bbox=(90.33, 23.69, 90.51, 23.90))
    assert chosen is not None
    assert chosen["id"] == "LC08_137044_20160303"


def test_windowed_utm_raster_read_crops_to_dhaka_bbox(tmp_path):
    from src.stac_fetcher import read_bbox_window

    # Create a real UTM Zone 46N (EPSG:32646) GeoTIFF larger than Dhaka
    dhaka_bbox = (90.33, 23.69, 90.51, 23.90)
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32646", always_xy=True)
    x_min, y_min = to_utm.transform(90.20, 23.55)
    x_max, y_max = to_utm.transform(90.65, 24.05)

    full_h, full_w = 300, 300
    full_transform = from_bounds(x_min, y_min, x_max, y_max, full_w, full_h)
    data = np.full((full_h, full_w), 46562, dtype=np.uint16)

    tif_path = tmp_path / "synthetic_utm46n.tif"
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=full_h,
        width=full_w,
        count=1,
        dtype="uint16",
        crs="EPSG:32646",
        transform=full_transform,
    ) as dst:
        dst.write(data, 1)

    cropped, win_transform, crs = read_bbox_window(str(tif_path), dhaka_bbox)
    assert cropped.shape[0] < full_h
    assert cropped.shape[1] < full_w
    assert cropped.shape[0] > 50 and cropped.shape[1] > 50
    assert (cropped == 46562).all()
    assert crs.to_epsg() == 32646
