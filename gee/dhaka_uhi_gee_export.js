/**
 * Capital Dhaka 10-Year Urban Heat Island (LST) & Green Cover (NDVI) Analysis
 * Google Earth Engine (GEE) Companion Script — Landsat 8/9 Collection 2 Level 2
 *
 * Paste into https://code.earthengine.google.com/ to inspect or export GeoTIFFs to Google Drive.
 * (Note: Our Python STAC pipeline fetches the same USGS Landsat C2L2 scenes directly without GEE auth.)
 */

var dhaka = ee.Geometry.Rectangle([90.33, 23.69, 90.51, 23.90]);
Map.centerObject(dhaka, 11);

function maskAndScaleLandsatC2(image) {
  var qa = image.select('QA_PIXEL');
  // Bits 0 (Fill), 1 (Dilated Cloud), 2 (Cirrus), 3 (Cloud), 4 (Cloud Shadow)
  var mask = qa.bitwiseAnd(1 << 0).eq(0)
    .and(qa.bitwiseAnd(1 << 1).eq(0))
    .and(qa.bitwiseAnd(1 << 2).eq(0))
    .and(qa.bitwiseAnd(1 << 3).eq(0))
    .and(qa.bitwiseAnd(1 << 4).eq(0));

  var optical = image.select(['SR_B3', 'SR_B4', 'SR_B5', 'SR_B6'])
    .multiply(0.0000275).add(-0.2);

  var lstC = image.select('ST_B10')
    .multiply(0.00341802).add(149.0).subtract(273.15)
    .rename('LST_C');

  var ndvi = optical.normalizedDifference(['SR_B5', 'SR_B4']).rename('NDVI');
  var ndbi = optical.normalizedDifference(['SR_B6', 'SR_B5']).rename('NDBI');
  var ndwi = optical.normalizedDifference(['SR_B3', 'SR_B5']).rename('NDWI');

  return image.addBands([optical, lstC, ndvi, ndbi, ndwi], null, true)
    .updateMask(mask)
    .clip(dhaka);
}

function getPreMonsoonComposite(year) {
  var start = ee.Date.fromYMD(year, 2, 15);
  var end = ee.Date.fromYMD(year, 5, 20);

  var l8 = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
    .filterBounds(dhaka)
    .filterDate(start, end)
    .filter(ee.Filter.lt('CLOUD_COVER', 30));

  var l9 = ee.ImageCollection('LANDSAT/LC09/C02/T1_L2')
    .filterBounds(dhaka)
    .filterDate(start, end)
    .filter(ee.Filter.lt('CLOUD_COVER', 30));

  return l8.merge(l9)
    .map(maskAndScaleLandsatC2)
    .median()
    .set('year', year);
}

var comp2016 = getPreMonsoonComposite(2016);
var comp2025 = getPreMonsoonComposite(2025);
var lstDiff = comp2025.select('LST_C').subtract(comp2016.select('LST_C')).rename('LST_Change_C');
var ndviDiff = comp2025.select('NDVI').subtract(comp2016.select('NDVI')).rename('NDVI_Change');

Map.addLayer(comp2016.select('NDVI'), {min: 0.0, max: 0.5, palette: ['#d73027', '#fee08b', '#1a9850']}, 'NDVI 2016');
Map.addLayer(comp2025.select('NDVI'), {min: 0.0, max: 0.5, palette: ['#d73027', '#fee08b', '#1a9850']}, 'NDVI 2025');
Map.addLayer(comp2025.select('LST_C'), {min: 26, max: 42, palette: ['#313695', '#74add1', '#fed976', '#f46d43', '#a50026']}, 'LST (°C) 2025');
Map.addLayer(lstDiff, {min: -3, max: 6, palette: ['#2166ac', '#f7f7f7', '#b2182b']}, '10-Yr LST Warming (°C)');

Export.image.toDrive({
  image: comp2025.select(['NDVI', 'NDBI', 'NDWI', 'LST_C']).addBands([lstDiff, ndviDiff]),
  description: 'Dhaka_UHI_2016_2025_Summary',
  region: dhaka,
  scale: 30,
  maxPixels: 1e9
});
