"""Stage 2: build the labeled point dataset (positives + sampled negatives + features).

Usage:
  python 02_build_dataset.py                       # main dataset -> data/processed/dataset_main.csv
  python 02_build_dataset.py --tag alt --buffer-m 2500 --neg-ratio 2 --seed 1   # robustness variant
"""
import argparse
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree

import config as C
from terrain import derive_terrain
from download_dem import download_dem
from importlib import import_module

inspect_mod = import_module("01_inspect_inventory")


def sample_raster(path, xs, ys, pts_crs=C.WORK_CRS):
    """Sample band 1 at points given in pts_crs; returns float array with NaN for nodata."""
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f"{path} has no coordinate system. Keep its .prj / .aux.xml next to it "
                             "or assign one with: gdal_edit.py -a_srs EPSG:4269 file.tif")
        if str(src.crs) != pts_crs:
            tr = Transformer.from_crs(pts_crs, src.crs, always_xy=True)
            xs, ys = tr.transform(xs, ys)
        out = []
        for v in src.sample(zip(xs, ys), masked=True):
            out.append(np.nan if np.ma.is_masked(v[0]) else float(v[0]))
    arr = np.array(out, dtype="float64")
    arr[arr <= -9998] = np.nan           # common nodata sentinels (-9999, -3.4e38)
    return arr


def load_positives():
    df = inspect_mod.filter_inventory(inspect_mod.load_inventory())
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs="EPSG:4326")
    gdf = gdf.to_crs(C.WORK_CRS)
    # one point per grid cell (polygon centroids from dense inventories often collide)
    gdf["cx"] = (gdf.geometry.x // C.RES_M).astype(int)
    gdf["cy"] = (gdf.geometry.y // C.RES_M).astype(int)
    gdf = gdf.drop_duplicates(["cx", "cy"])
    if len(gdf) > C.MAX_POSITIVES:
        gdf = gdf.sample(C.MAX_POSITIVES, random_state=C.RANDOM_SEED)
    return gdf.reset_index(drop=True)


def sample_negatives(pos_xy, hull, n, buffer_m, rng):
    tree = cKDTree(pos_xy)
    minx, miny, maxx, maxy = hull.bounds
    keep = []
    while sum(len(k) for k in keep) < n:
        cand = np.c_[rng.uniform(minx, maxx, 20000), rng.uniform(miny, maxy, 20000)]
        cand = cand[shapely.contains_xy(hull, cand[:, 0], cand[:, 1])]
        cand = cand[tree.query(cand)[0] > buffer_m]
        keep.append(cand)
    return np.vstack(keep)[:n]


def main(args):
    rng = np.random.default_rng(args.seed)
    pos = load_positives()
    print(f"Positives after filtering/dedup: {len(pos)}")
    if len(pos) < 200:
        print("WARNING: very few positives. Relax MIN_CONFIDENCE or pick a denser inventory.")

    pos_xy = np.c_[pos.geometry.x, pos.geometry.y]
    union = pos.geometry.union_all() if hasattr(pos.geometry, "union_all") else pos.unary_union
    hull = union.convex_hull.buffer(C.HULL_BUFFER_M)
    n_neg = int(round(len(pos) * args.neg_ratio))
    neg_xy = sample_negatives(pos_xy, hull, n_neg, args.buffer_m, rng)

    df = pd.DataFrame({
        "x": np.r_[pos_xy[:, 0], neg_xy[:, 0]],
        "y": np.r_[pos_xy[:, 1], neg_xy[:, 1]],
        "label": np.r_[np.ones(len(pos), int), np.zeros(len(neg_xy), int)],
    })

    # study-area extent in lon/lat (used for the DEM download and to clip the faults)
    hx, hy = zip(*hull.buffer(2000).exterior.coords)
    hlon, hlat = Transformer.from_crs(C.WORK_CRS, "EPSG:4326", always_xy=True).transform(hx, hy)
    bbox_ll = (min(hlon), min(hlat), max(hlon), max(hlat))

    # ---- terrain (derived from DEM) ----
    derived = C.PROC / "derived"
    if not C.DEM_FILE.exists() and C.AUTO_DOWNLOAD_DEM:
        pad = 0.01
        download_dem((bbox_ll[0] - pad, bbox_ll[1] - pad, bbox_ll[2] + pad, bbox_ll[3] + pad))
    if C.DEM_FILE.exists():
        b = hull.buffer(2000).bounds
        paths = derive_terrain(C.DEM_FILE, b, derived, C.WORK_CRS, C.RES_M)
        for name, p in paths.items():
            df[name] = sample_raster(p, df.x.values, df.y.values)
    else:
        print(f"WARNING: {C.DEM_FILE} missing -> no terrain features")

    # ---- simple continuous rasters ----
    for col, f in {"rain": C.PRECIP_FILE, "clay": C.CLAY_FILE, "sand": C.SAND_FILE, "pga": C.PGA_FILE}.items():
        if f.exists():
            df[col] = sample_raster(f, df.x.values, df.y.values)
        else:
            print(f"note: {f.name} missing -> skipping '{col}'")

    # ---- land cover (categorical -> grouped one-hot, forest = reference) ----
    if C.NLCD_FILE.exists():
        code = sample_raster(C.NLCD_FILE, df.x.values, df.y.values)
        known = {c for v in C.NLCD_GROUPS.values() for c in v}
        valid = np.isin(code, list(known))
        for g, codes in C.NLCD_GROUPS.items():
            df[g] = np.where(valid, np.isin(code, codes).astype(float), np.nan)
        df = df.drop(columns=["lc_forest"])
    else:
        print(f"note: {C.NLCD_FILE.name} missing -> skipping land cover")

    # ---- seismic: distance to nearest Quaternary fault (km) ----
    if C.FAULTS_FILE.exists():
        # read only faults within ~3 degrees (~300 km) of the study area, then reproject.
        # (the national file has 100k+ lines and Aleutian geometry that crosses +/-180 degrees)
        fpad = 3.0
        fbox = (bbox_ll[0] - fpad, bbox_ll[1] - fpad, bbox_ll[2] + fpad, bbox_ll[3] + fpad)
        faults = gpd.read_file(C.FAULTS_FILE, layer=C.FAULTS_LAYER, bbox=fbox).to_crs(C.WORK_CRS)
        print(f"Faults within {fpad} deg of study area: {len(faults)}")
        faults = faults[faults.geometry.notna() & ~faults.geometry.is_empty]
        if len(faults):
            tree = shapely.STRtree(list(faults.geometry))
            pts = shapely.points(df.x.values, df.y.values)
            _, dist = tree.query_nearest(pts, return_distance=True, all_matches=False)
            df["fault_dist_km"] = dist / 1000.0
        else:
            print("note: no faults near the study area -> skipping fault distance")
    else:
        print(f"note: {C.FAULTS_FILE.name} missing -> skipping fault distance")

    # ---- seismic: earthquake count within radius (ComCat export) ----
    if C.QUAKES_CSV.exists():
        q = pd.read_csv(C.QUAKES_CSV)
        q = q[q["mag"] >= C.QUAKE_MIN_MAG].dropna(subset=["latitude", "longitude"])
        tr = Transformer.from_crs("EPSG:4326", C.WORK_CRS, always_xy=True)
        qx, qy = tr.transform(q["longitude"].values, q["latitude"].values)
        qtree = cKDTree(np.c_[qx, qy])
        df["quake_count"] = qtree.query_ball_point(df[["x", "y"]].values, C.QUAKE_RADIUS_M, return_length=True)

    n0 = len(df)
    df = df.dropna().reset_index(drop=True)
    print(f"Dropped {n0 - len(df)} rows with missing/nodata values")
    print(df.label.value_counts().rename({1: "landslide", 0: "no landslide"}).to_string())
    out = C.PROC / f"dataset_{args.tag}.csv"
    df.to_csv(out, index=False)
    print(f"Saved {out}  ({len(df)} rows, {df.shape[1] - 3} features)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--buffer-m", type=float, default=C.NEG_BUFFER_M)
    ap.add_argument("--neg-ratio", type=float, default=C.NEG_RATIO)
    ap.add_argument("--seed", type=int, default=C.RANDOM_SEED)
    main(ap.parse_args())
