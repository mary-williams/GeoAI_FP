"""Download a 3DEP DEM for a lon/lat bounding box with the `py3dep` package -> data/raw/dem.tif.

Standalone:  python download_dem.py --bbox -122.6 47.2 -121.8 47.8
Automatic:   02_build_dataset.py calls this when data/raw/dem.tif is missing and
             AUTO_DOWNLOAD_DEM = True in config.py (bbox = study area computed from the landslide points).

Needs internet. 3DEP's staged data is served at 10, 30 or 60 m; other resolutions use the slower dynamic service.
Very large boxes can exhaust memory: lower DEM_DOWNLOAD_RES_M to 60 or narrow the study area.
"""
import argparse
from pathlib import Path

import config as C


def download_dem(bbox_lonlat, out_path=C.DEM_FILE, resolution=C.DEM_DOWNLOAD_RES_M):
    """bbox_lonlat = (min_lon, min_lat, max_lon, max_lat) in EPSG:4326."""
    try:
        import py3dep
    except ImportError as e:
        raise SystemExit("py3dep is not installed. Run: pip install py3dep rioxarray") from e

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = bbox_lonlat
    approx_cells = ((x1 - x0) * 85_000 / resolution) * ((y1 - y0) * 111_000 / resolution)
    print(f"Requesting 3DEP DEM at {resolution} m for bbox {tuple(round(v, 3) for v in bbox_lonlat)} "
          f"(~{approx_cells / 1e6:.0f} M cells)")
    if approx_cells > 6e7:
        print("WARNING: this is a big request. If it fails or runs out of memory, use a coarser "
              "resolution (DEM_DOWNLOAD_RES_M = 60) or a smaller study area.")

    dem = py3dep.get_dem(tuple(bbox_lonlat), resolution=resolution, crs=4326)
    if dem.rio.crs is None:
        dem = dem.rio.write_crs("EPSG:4326")
    dem.rio.to_raster(out_path)           # rioxarray is installed as a py3dep dependency
    print(f"Saved {out_path}")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", nargs=4, type=float, required=True,
                    metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"))
    ap.add_argument("--res", type=int, default=C.DEM_DOWNLOAD_RES_M, help="10, 30 or 60 (meters)")
    ap.add_argument("--out", type=Path, default=C.DEM_FILE)
    a = ap.parse_args()
    download_dem(a.bbox, a.out, a.res)
