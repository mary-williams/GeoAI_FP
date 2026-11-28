# Which factors predict landslides? Linear vs. nonlinear ML (LR vs. RF)

Research question: *Which landslide conditioning and triggering factors (terrain, land cover, soil,
rainfall, seismic proximity) contribute most to landslide susceptibility prediction in [region], and do the
rankings differ between a linear model (logistic regression) and a nonlinear model (random forest)?*

## Quick start (no real data needed, ~1 minute)
```bash
pip install -r requirements.txt
python demo_tabular.py                                              # SYNTHETIC data, for testing only
python 03_run_experiments.py --data data/processed/dataset_demo.csv --tag demo
python 04_make_figures.py --tag demo
```
Stages 3-4 only need numpy/pandas/scikit-learn/matplotlib. Stages 1-2 need geopandas + rasterio.
Never report demo numbers; they come from a made-up generating function.

## Data sources
Checked in this session = the page was opened or turned up in a search. The rest are from memory:
confirm the link and the file format before relying on them.

| Role | Dataset | Where | Status |
|---|---|---|---|
| **Labels** | USGS *Landslide Inventories across the United States* v3.0 (Feb 2025). Point/polygon-centroid records with `Lat_N`, `Lon_W`, `Confidence` (1-8), `LS_Type`, `Inventory`; CC0. Download the CSV. | https://www.sciencebase.gov/catalog/item/671eef1fd34ed0f827ea9f12 (DOI 10.5066/P14AJF8I) | Checked |
| Terrain | USGS 3DEP DEM (slope, aspect, curvature are derived from it by `terrain.py`) | Downloaded automatically by `download_dem.py` using the `py3dep` package (docs: https://github.com/hyriver/py3dep). Manual fallback: The National Map downloader https://apps.nationalmap.gov/downloader/ | `py3dep` docs checked; code not run (needs internet) |
| Rainfall | PRISM 1991-2020 annual precipitation normal, 800 m or 4 km | https://prism.oregonstate.edu/normals | Checked |
| Land cover | NLCD (MRLC) land-cover classes | https://www.mrlc.gov/data | From memory |
| Soil | POLARIS soil properties (clay %, sand %); alternative: gSSURGO | http://hydrology.cee.duke.edu/POLARIS/ | From memory |
| Faults | USGS Quaternary Fault and Fold Database (shapefile/KML) | https://www.usgs.gov/programs/earthquake-hazards/faults | Checked |
| Earthquakes | USGS ComCat catalog export (CSV with `latitude, longitude, mag`) | https://earthquake.usgs.gov/earthquakes/search/ | From memory |
| Shaking (optional) | USGS National Seismic Hazard Model PGA raster | https://earthquake.usgs.gov/hazards/hazmaps/ | From memory |

Put the downloads in `data/raw/` using the file names in `config.py` (`dem.tif`, `precip.tif`, `nlcd.tif`,
`clay.tif`, `sand.tif`, `faults.shp`, optional `quakes.csv`, `pga.tif`). A missing file is skipped with a warning,
so you can begin with a partial set. Rasters can be in any CRS; they are sampled by transforming the points.
PRISM may arrive as `.bil` (with `.hdr`) or `.tif`. rasterio reads both, but you must point `PRECIP_FILE` at it.
Rainfall is a 30-year climatological normal, so it is a proxy for how wet a place is, not for storm triggering.

## Step by step
1. **Pick the region** (`python 01_inspect_inventory.py`). It lists each source inventory with usable record counts and
   extents. Choose one inventory with >= ~1,000 usable records, then set `INVENTORY_NAMES` / `BBOX_LONLAT` in `config.py`.
   Staying inside one source inventory means "no landslide" points come from places that were actually mapped.
2. **Download** rainfall, land cover, soil, faults for that bounding box (table above). The DEM is fetched for you:
   `02_build_dataset.py` calls `download_dem.py` when `data/raw/dem.tif` is missing (`AUTO_DOWNLOAD_DEM` in `config.py`),
   or run it yourself: `python download_dem.py --bbox MIN_LON MIN_LAT MAX_LON MAX_LAT`. Clip them first
   if they are huge.
3. **Build the dataset** (`python 02_build_dataset.py`).
   - Positives: filtered by confidence, gullies/avalanche chutes removed, one per grid cell.
   - Negatives: random points inside the convex hull of the positives, farther than `NEG_BUFFER_M` from any positive.
   - Features: terrain from the DEM (elevation, slope, sin/cos aspect, curvature), rainfall, grouped land-cover
     dummies (forest = reference), clay/sand, distance to nearest fault, nearby-earthquake count.
   - Writes `data/processed/dataset_main.csv`.
4. **Run the experiment** (`python 03_run_experiments.py --data data/processed/dataset_main.csv --tag main`).
   - VIF screening (drops features above `--vif 5`).
   - KMeans spatial blocks + `GroupKFold`, so neighbouring points never straddle train/test.
   - LR (standardized) and RF; AUC, accuracy, F1, precision, recall, Cohen's kappa per fold.
   - Importance on held-out folds: permutation importance (AUC drop), grouped permutation by factor group,
     mean |SHAP| (LR contribution = coef x standardized value; RF via TreeSHAP when `shap` is installed),
     univariate AUC, plus model-free mutual information and LR coefficients.
   - Mean rank +/- SD across folds, and LR-vs-RF agreement (Spearman, Kendall, top-3 overlap, per-fold rho).
   - Random-CV vs spatial-CV AUC for each model (how much random splits overstate performance).
   - Add `--tune` for nested spatial tuning of C (LR) and depth/leaf size (RF).
5. **Robustness**: `python 02_build_dataset.py --tag alt --buffer-m 2500 --neg-ratio 2 --seed 1`, then
   `python 03_run_experiments.py --data data/processed/dataset_alt.csv --tag alt`.
6. **Figures + comparison**: `python 04_make_figures.py --tag main --compare alt`.
   Open `results/main/`. Key files:
   `agreement_LR_vs_RF.csv`, `importance_summary.csv`, `rank_disagreement.csv`, `random_vs_spatial_cv.csv`,
   `fig2/fig3` (importance), `fig5` (rank comparison), `fig7` (partial dependence: the evidence that a
   disagreement is a nonlinear or threshold effect).

## Reading the results
- RF AUC > LR AUC by a clear margin means nonlinear structure matters.
- Factor high in RF, low in LR: look at `fig7`. A curve or threshold supports a nonlinear effect.
- Group-level ranking answers "which *type* of data is worth collecting" more robustly than single features.
- High `robustness` Spearman rho means the ranking is not an artifact of how negatives were sampled.
- Importance is predictive contribution in this region, not physical causation.

## Known limitations (also your "Critics" slide)
- Inventories are biased toward roads and populated areas; "no landslide" points are unconfirmed.
- Rainfall is a climatological average, so a low rainfall rank does not mean rain is unimportant as a trigger.
- Land cover is from one year while landslides span decades.
- One region, two model families.
- Stages 1-2 (GIS) were only syntax-checked when this project was written. Stages 3-4 were run end to end on
  synthetic data. Expect to fix small path/format issues the first time you run stages 1-2 on real files.
