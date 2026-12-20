"""Geographic zone definitions for Capital Dhaka (Dhaka Metropolitan Area)."""

from __future__ import annotations

from pathlib import Path
import geopandas as gpd
from shapely.geometry import Polygon

# Bounding box covering Greater Capital Dhaka (West, South, East, North in WGS84)
DHAKA_BBOX_WGS84: tuple[float, float, float, float] = (90.330, 23.690, 90.510, 23.900)
MOTIJHEEL_CBD_LATLON: tuple[float, float] = (23.730, 90.418)

_ZONE_SPECS = [
    {
        "zone_id": "Z01",
        "zone_name": "Mirpur West & Botanical Garden",
        "zone_name_bn": "মিরপুর পশ্চিম ও বোটানিক্যাল গার্ডেন",
        "zone_type": "Urban Green Sink & Residential",
        "coords": [(90.338, 23.795), (90.362, 23.795), (90.362, 23.828), (90.338, 23.828)],
    },
    {
        "zone_id": "Z02",
        "zone_name": "Pallabi & Mirpur North",
        "zone_name_bn": "পল্লবী ও মিরপুর উত্তর (১০-১২)",
        "zone_type": "High-Density Residential",
        "coords": [(90.362, 23.802), (90.388, 23.802), (90.388, 23.842), (90.362, 23.842)],
    },
    {
        "zone_id": "Z03",
        "zone_name": "Uttara & Airport",
        "zone_name_bn": "উত্তরা ও বিমানবন্দর",
        "zone_type": "Planned Urban & Transit",
        "coords": [(90.372, 23.848), (90.414, 23.848), (90.414, 23.892), (90.372, 23.892)],
    },
    {
        "zone_id": "Z04",
        "zone_name": "Dakshinkhan & Ashkona",
        "zone_name_bn": "দক্ষিণখান ও আশকোনা",
        "zone_type": "Rapid Peri-Urban Expansion",
        "coords": [(90.415, 23.845), (90.448, 23.845), (90.448, 23.888), (90.415, 23.888)],
    },
    {
        "zone_id": "Z05",
        "zone_name": "Purbachal & Khilkhet East",
        "zone_name_bn": "পূর্বাচল ও খিলক্ষেত পূর্ব",
        "zone_type": "Green-to-Township Transition",
        "coords": [(90.450, 23.822), (90.502, 23.822), (90.502, 23.868), (90.450, 23.868)],
    },
    {
        "zone_id": "Z06",
        "zone_name": "Bashundhara & Badda North",
        "zone_name_bn": "বসুন্ধরা ও উত্তর বাড্ডা",
        "zone_type": "Rapid Eastward Urbanization",
        "coords": [(90.422, 23.788), (90.462, 23.788), (90.462, 23.822), (90.422, 23.822)],
    },
    {
        "zone_id": "Z07",
        "zone_name": "Gulshan, Banani & Baridhara",
        "zone_name_bn": "গুলশান, বনানী ও বারিধারা",
        "zone_type": "Mixed Commercial & Lakeside",
        "coords": [(90.396, 23.778), (90.422, 23.778), (90.422, 23.818), (90.396, 23.818)],
    },
    {
        "zone_id": "Z08",
        "zone_name": "Mohammadpur, Adabor & Bosila",
        "zone_name_bn": "মোহাম্মদপুর, আদাবর ও বসিলা",
        "zone_type": "Floodplain Housing Expansion",
        "coords": [(90.338, 23.748), (90.372, 23.748), (90.372, 23.782), (90.338, 23.782)],
    },
    {
        "zone_id": "Z09",
        "zone_name": "Dhanmondi, Ramna & Sher-e-Bangla",
        "zone_name_bn": "ধানমন্ডি, রমনা ও শেরেবাংলা নগর",
        "zone_type": "Historic Urban Parks & Mixed",
        "coords": [(90.372, 23.732), (90.395, 23.732), (90.395, 23.770), (90.372, 23.770)],
    },
    {
        "zone_id": "Z10",
        "zone_name": "Tejgaon Industrial & Karwan Bazar",
        "zone_name_bn": "তেজগাঁও শিল্পাঞ্চল ও কারওয়ান বাজার",
        "zone_type": "Industrial & Commercial Core",
        "coords": [(90.395, 23.750), (90.415, 23.750), (90.415, 23.778), (90.395, 23.778)],
    },
    {
        "zone_id": "Z11",
        "zone_name": "Rampura, Khilgaon & Aftabnagar",
        "zone_name_bn": "রামপুরা, খিলগাঁও ও আফতাবনগর",
        "zone_type": "Wetland-to-Residential Corridor",
        "coords": [(90.416, 23.746), (90.456, 23.746), (90.456, 23.784), (90.416, 23.784)],
    },
    {
        "zone_id": "Z12",
        "zone_name": "Motijheel, Paltan & Mugda",
        "zone_name_bn": "মতিঝিল, পল্টন ও মুগদা",
        "zone_type": "Central Business District (CBD)",
        "coords": [(90.408, 23.720), (90.438, 23.720), (90.438, 23.746), (90.408, 23.746)],
    },
    {
        "zone_id": "Z13",
        "zone_name": "Old Dhaka (Lalbagh & Kotwali)",
        "zone_name_bn": "পুরান ঢাকা (লালবাগ ও কোতোয়ালি)",
        "zone_type": "Ultra-Dense Historic Core",
        "coords": [(90.382, 23.704), (90.412, 23.704), (90.412, 23.726), (90.382, 23.726)],
    },
    {
        "zone_id": "Z14",
        "zone_name": "Jatrabari, Shyampur & Demra",
        "zone_name_bn": "যাত্রাবাড়ী, শ্যামপুর ও ডেমরা",
        "zone_type": "Industrial & Highway Corridor",
        "coords": [(90.422, 23.696), (90.478, 23.696), (90.478, 23.722), (90.422, 23.722)],
    },
]


def get_dhaka_zones_gdf() -> gpd.GeoDataFrame:
    """Return a GeoDataFrame (EPSG:4326) of Capital Dhaka's 14 urban analysis zones."""
    records = []
    for spec in _ZONE_SPECS:
        poly = Polygon(spec["coords"])
        c = poly.centroid
        records.append(
            {
                "zone_id": spec["zone_id"],
                "zone_name": spec["zone_name"],
                "zone_name_bn": spec["zone_name_bn"],
                "zone_type": spec["zone_type"],
                "centroid_lat": round(float(c.y), 5),
                "centroid_lon": round(float(c.x), 5),
                "geometry": poly,
            }
        )
    gdf = gpd.GeoDataFrame(records, crs="EPSG:4326")
    # Compute approximate area in km^2 using UTM Zone 46N (EPSG:32646)
    gdf["area_km2"] = (gdf.to_crs("EPSG:32646").geometry.area / 1e6).round(2)
    return gdf


def save_dhaka_zones_geojson(out_path: str | Path) -> Path:
    """Export Dhaka zones to GeoJSON."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    gdf = get_dhaka_zones_gdf()
    gdf.to_file(out, driver="GeoJSON")
    return out
