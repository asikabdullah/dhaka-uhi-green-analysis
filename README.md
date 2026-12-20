# Capital Dhaka: 10-Year Urban Heat Island (LST) & Green Cover (NDVI) Geospatial ML Analysis

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://dhaka-uhi-green-analysis.streamlit.app/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Live Interactive Explorer:** [Launch the Streamlit Web App](https://dhaka-uhi-green-analysis.streamlit.app/) — explore 11 years (2015–2025) of USGS Landsat 8/9 imagery across 14 Capital Dhaka zones, run the live **What-If Tree-Planting & Wetland Cooling Simulator**, and inspect 2030 heat-risk forecasts.

End-to-end **Data Science, Remote Sensing & Geospatial Machine Learning** project analyzing **10+ years (2015–2025) of real USGS Landsat 8 & 9 Collection 2 Level-2 satellite imagery** over **Capital Dhaka (Dhaka Metropolitan Area)** to quantify how vegetation and wetland loss drive the **Urban Heat Island (UHI)** effect—and to forecast **2030 heat-risk hotspots** and simulate counterfactual **urban tree-planting cooling impacts**.

![Capital Dhaka 10-Year Satellite NDVI & LST Comparison](outputs/figures/01_dhaka_satellite_comparison_maps.png)

---

## Key Empirical Findings (Capital Dhaka, 2015–2025 Pre-Monsoon Season)

| Metric | Result (USGS Landsat 8/9 C2L2) |
| :--- | :--- |
| **Temporal Coverage** | 11 annual cloud-screened pre-monsoon scenes (`2015–2025`, WRS-2 `137/044`) across **14 Dhaka zones** |
| **Citywide Green Cover Shift** | **57.53% (2015) → 52.40% (2025)** (**−5.12 percentage points** lost; 11 of 14 zones lost vegetation) |
| **Top Green-Loss Hotspots** | Uttara & Airport (**−15.8%**), Jatrabari–Shyampur–Demra (**−13.2%**), Mirpur West (**−12.1%**), Rampura–Aftabnagar (**−8.2%**) |
| **Hottest 2025 Zone** | **Tejgaon Industrial & Karwan Bazar (40.80 °C)** & **Old Dhaka (40.48 °C)** — **+3.81 °C** hotter than Dhaka's coolest green buffer |
| **NDVI vs LST Physical Slope** | **−8.9 °C per unit NDVI** ($r = -0.65$) |
| **Geospatial ML Validation** | **Leave-One-Year-Out CV $R^2 = 0.950$**, **RMSE = 0.76 °C**, **MAE = 0.61 °C** |
| **+15% Green Canopy Simulation** | Up to **−1.22 °C** surface cooling in industrial/dense zones (**−0.51 °C** citywide average) |

---

## Visual Highlights

### 1. Zone-Level Green Cover Loss & Physical NDVI–LST Coupling
![Zone Green Loss & NDVI-LST Regression](outputs/figures/02_zone_green_loss_and_ndvi_lst_coupling.png)

### 2. Leave-One-Year-Out Geospatial ML Validation & Feature Importance
![ML Cross-Validation & Feature Importance](outputs/figures/03_ml_validation_and_feature_importance.png)

### 3. 2030 Heat-Risk Forecast & Counterfactual "+15% Green Canopy" Simulator
![2030 Forecast & Greening Simulator](outputs/figures/04_2030_forecast_and_greening_cooling.png)

---

## Architecture & Methodology

1. **Zero-Key Real Satellite Pipeline (`src/stac_fetcher.py`)**
   - Queries open STAC catalogs (Microsoft Planetary Computer / AWS Earth Search) for pre-monsoon **Landsat 8 & 9 Collection 2 Level-2** scenes over Dhaka (`WRS-2 Path 137 / Row 044`).
   - Uses windowed Cloud-Optimized GeoTIFF (COG) HTTP range reads (`rasterio`) so only Capital Dhaka's `~20 × 23 km` bounding box is streamed—no multi-gigabyte full-scene downloads or GEE login required.
   - Verifies Dhaka's actual `QA_PIXEL` clear-sky fraction over the city before ingesting optical and thermal bands.
   - Includes a companion **Google Earth Engine** script (`gee/dhaka_uhi_gee_export.js`) for GEE Code Editor users.

2. **Physical Remote Sensing Engine (`src/spectral.py` & `src/dhaka_zones.py`)**
   - Official USGS Collection 2 Level-2 scaling for Surface Reflectance (`SR_B3`, `SR_B4`, `SR_B5`, `SR_B6`) and Thermal Infrared Land Surface Temperature (`ST_B10` → °C).
   - Computes **NDVI** (Green Vegetation), **NDBI** (Impervious Built-Up Concrete), **NDWI** (Surface Water), **UHI Intensity (°C)**, and **UTFVI** across **14 distinct zones of Capital Dhaka**.

3. **Geospatial Machine Learning & Counterfactual Simulator (`src/ml_model.py`)**
   - Decomposes Land Surface Temperature into synoptic acquisition-day baseline + land-cover/morphology UHI anomaly (`Ridge` + `ExtraTreesRegressor` ensemble).
   - Evaluated with **Leave-One-Year-Out (`GroupKFold` by year)** cross-validation.
   - **2030 Heat-Risk Forecast** & **What-If Greening Simulator** (`+0%` to `+35%` green canopy & wetland restoration).

4. **Interactive Streamlit + Folium Dashboard (`app.py`) & Research Notebook (`notebooks/dhaka_uhi_10yr_analysis.ipynb`)**
   - Explore any year (`2015–2025`), inspect zone trends, and move interactive greening sliders live on a Dhaka choropleth map.

---

## Quick Start

```bash
git clone https://github.com/asikabdullah/dhaka-uhi-green-analysis.git
cd dhaka-uhi-green-analysis

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Run automated unit test suite
pytest

# 2. Launch Interactive Dhaka UHI & Greening Web Dashboard
streamlit run app.py

# 3. (Optional) Re-fetch 2015-2025 Landsat scenes from STAC & regenerate rasters/charts
python run_pipeline.py
```

---

## Project Structure

```text
dhaka-uhi-green-analysis/
├── app.py                              # Interactive Streamlit + Folium Web Dashboard
├── run_pipeline.py                     # End-to-end STAC ingestion, ML training & figure generator
├── run_dashboard.bat                   # One-click Windows launcher for the Streamlit dashboard
├── requirements.txt                    # Python dependencies
├── gee/
│   └── dhaka_uhi_gee_export.js         # Companion Google Earth Engine Code Editor script
├── notebooks/
│   └── dhaka_uhi_10yr_analysis.ipynb   # Research & thesis summary Jupyter Notebook
├── outputs/
│   └── figures/                        # High-resolution 200-DPI publication PNG charts
├── data/
│   └── processed/                      # Dhaka GeoJSON, 10-yr CSV panel, 2030 forecast & ML bundle
├── src/
│   ├── dhaka_zones.py                  # 14 Capital Dhaka metropolitan zone GeoDataFrame polygons
│   ├── spectral.py                     # USGS Landsat C2L2 scaling, QA cloud masking & zonal stats
│   ├── stac_fetcher.py                 # Windowed COG STAC satellite fetcher (2015-2025)
│   ├── ml_model.py                     # Leave-One-Year-Out Geospatial ML, 2030 forecast & simulator
│   ├── plotting.py                     # Publication-grade raster & statistical figures
│   └── dashboard_maps.py               # Interactive Folium choropleth & tooltip builders
└── tests/                              # Pytest TDD verification suite (13 tests)
```
