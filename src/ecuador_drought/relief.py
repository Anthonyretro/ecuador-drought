"""Read and shade the Copernicus export without changing the source file."""

import matplotlib.colors as colors
import numpy as np


def read_relief(path, country, expected):
    """Validate the projected elevation raster before shading and masking to Ecuador."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import geometry_mask
    from rasterio.transform import array_bounds
    from rasterio.warp import calculate_default_transform, reproject

    with rasterio.open(path, "r") as raster:
        crs = expected["exported_projection"]
        scale = expected["exported_resolution_m"]
        if (raster.count != 1 or raster.crs != rasterio.crs.CRS.from_string(crs)
                or not np.allclose(raster.res, scale, rtol=0, atol=1)):
            raise ValueError("The GeoTIFF must hold one elevation band in EPSG:3857 at about 250 m.")
        shapes = country.to_crs(crs).geometry
        xmin, ymin, xmax, ymax = shapes.total_bounds
        left, bottom, right, top = raster.bounds
        if not (left <= xmin and bottom <= ymin and right >= xmax and top >= ymax):
            raise ValueError("The GeoTIFF does not cover continental Ecuador.")
        land = geometry_mask(shapes, raster.shape, raster.transform, invert=True)
        elevation = raster.read(1, masked=True).astype("float32").filled(np.nan)
        valid = np.isfinite(elevation) & (elevation != -9999)
        if valid[land].mean() < 0.99 or not 4000 < np.max(elevation[land & valid]) < 7000:
            raise ValueError("The GeoTIFF has gaps or elevations that do not match the GLO-30 export.")
        elevation[~valid] = np.nan

        illumination = colors.LightSource(azdeg=315, altdeg=45).hillshade(
            elevation, vert_exag=1, dx=raster.res[0], dy=raster.res[1],
        )
        shade = np.clip(0.94 - 0.22 * (1 - illumination) - 0.13 * np.clip(elevation, 0, 6000) / 6000,
                        0.58, 0.98)
        dst_transform, width, height = calculate_default_transform(
            raster.crs, country.crs, raster.width, raster.height, *raster.bounds,
        )
        target = np.full((height, width), np.nan, dtype=np.float32)
        reproject(shade.astype("float32"), target, src_transform=raster.transform, src_crs=raster.crs,
                  src_nodata=np.nan, dst_transform=dst_transform, dst_crs=country.crs, dst_nodata=np.nan,
                  resampling=Resampling.bilinear)
    display_land = geometry_mask(country.geometry, target.shape, dst_transform, invert=True)
    display = np.ma.masked_where(~display_land | ~np.isfinite(target), target)
    west, south, east, north = array_bounds(height, width, dst_transform)
    return display, (west, east, south, north)
