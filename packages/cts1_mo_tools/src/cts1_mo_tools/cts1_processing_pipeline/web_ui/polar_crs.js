// A Leaflet CRS for the Image Map's polar views -- see `image_map_page`.
//
// Loaded as one of `ui.leaflet`'s `additional_resources`, which NiceGUI loads
// after setting `window.L` and before calling `L.map(...)`: a map's options
// can only carry JSON from Python, so `{crs: "cts1-polar"}` is swapped here
// for the CRS object itself.
//
// Map units are polar stereographic metres (EPSG:3413 or EPSG:3031), given to
// Leaflet as [northing, easting] "latlngs": Python does every projection, so
// the browser never needs proj4. The tile grid is NASA GIBS' for both: 512 px
// tiles, 8192 m a pixel at zoom 0, top-left corner at (-4194304, 4194304).
(() => {
  const L = window.L;
  if (L.cts1PolarCRS) return;
  const HALF_EXTENT_M = 4194304;
  const ZOOM0_M_PER_PX = 8192;
  L.cts1PolarCRS = L.extend({}, L.CRS.Simple, {
    transformation: new L.Transformation(1, HALF_EXTENT_M, -1, HALF_EXTENT_M),
    scale: (zoom) => 2 ** zoom / ZOOM0_M_PER_PX,
    zoom: (scale) => Math.log2(scale * ZOOM0_M_PER_PX),
  });
  const map = L.map;
  L.map = (element, options) =>
    map(element, options && options.crs === "cts1-polar" ? { ...options, crs: L.cts1PolarCRS } : options);
})();
