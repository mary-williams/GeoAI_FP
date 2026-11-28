"""Derive elevation, slope, aspect and curvature rasters from a DEM, on a metric grid."""
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling


def derive_terrain(dem_path, bounds, out_dir, crs="EPSG:5070", res=30):
    """bounds = (minx, miny, maxx, maxy) in `crs`. Writes 5 GeoTIFFs to out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    minx, miny, maxx, maxy = bounds
    width = int(np.ceil((maxx - minx) / res))
    height = int(np.ceil((maxy - miny) / res))
    transform = from_origin(minx, maxy, res, res)

    z = np.full((height, width), np.nan, dtype="float32")
    with rasterio.open(dem_path) as src:
        reproject(
            source=rasterio.band(src, 1), destination=z,
            src_transform=src.transform, src_crs=src.crs, src_nodata=src.nodata,
            dst_transform=transform, dst_crs=crs, dst_nodata=np.nan,
            resampling=Resampling.average,
        )

    gy, gx = np.gradient(z, res)                 # axis 0 = rows (south), axis 1 = cols (east)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = np.arctan2(-gx, gy)                 # downslope direction, radians clockwise from north
    gyy, _ = np.gradient(gy, res)
    _, gxx = np.gradient(gx, res)
    curv = gxx + gyy                             # Laplacian: >0 concave, <0 convex

    layers = {"elev": z, "slope": slope, "aspect_sin": np.sin(aspect),
              "aspect_cos": np.cos(aspect), "curv": curv}
    paths = {}
    for name, arr in layers.items():
        p = out_dir / f"{name}.tif"
        with rasterio.open(p, "w", driver="GTiff", height=height, width=width, count=1,
                           dtype="float32", crs=crs, transform=transform, nodata=np.nan,
                           compress="deflate") as dst:
            dst.write(arr.astype("float32"), 1)
        paths[name] = p
    return paths
