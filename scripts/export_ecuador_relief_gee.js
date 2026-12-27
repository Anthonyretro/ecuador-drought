// Run this script in the Google Earth Engine Code Editor with a registered
// account and project. Start the export to Drive from the Tasks tab.
var asset = 'COPERNICUS/DEM/GLO30_2024_1';
var name = 'ecuador_continental_glo30_2024_1_250m';

// The box covers continental Ecuador and leaves a margin for the hillshade.
// The figure code clips the relief to the Natural Earth boundary of Ecuador.
var region = ee.Geometry.Rectangle([-81.4, -5.35, -74.8, 1.75], null, false);
var tiles = ee.ImageCollection(asset).filterBounds(region).select('DEM').sort('system:index');
var nativeProjection = ee.Image(tiles.first()).projection();
var dem = tiles.mosaic().setDefaultProjection(nativeProjection);
var reduced = dem.reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024})
  .reproject({crs: 'EPSG:3857', scale: 250})
  .toFloat()
  .unmask(-9999, false);

print('Collection and tiles:', asset, tiles.size());
Map.centerObject(region, 7);
Map.addLayer(dem.clip(region), {min: 0, max: 6000, palette: ['ffffff', '777777', '303030']},
  'Copernicus GLO-30');

Export.image.toDrive({
  image: reduced,
  description: name,
  folder: 'ecuador_drought_relief',
  fileNamePrefix: name,
  region: region,
  crs: 'EPSG:3857',
  scale: 250,
  maxPixels: 2e7,
  fileFormat: 'GeoTIFF',
  formatOptions: {cloudOptimized: true, noData: -9999}
});
