"""Central settings. Edit this file, not the scripts."""
from pathlib import Path

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

WORK_CRS = "EPSG:5070"      # NAD83 / Conus Albers, units = meters
RES_M = 30                  # terrain raster resolution (use 90 if memory/time is a problem)

# ---------------- Labels (USGS Landslide Inventories across the US, v3) ----------------
# Download the CSV version from ScienceBase and put it in data/raw/.
INVENTORY_CSV = RAW / "us_ls_v3_point.csv"
MIN_CONFIDENCE = 3          # 1..8 scale (1=possible, 8=high). 3 = "likely landslide at/near location"
EXCLUDE_LS_TYPE_WORDS = ["gully", "avalanche"]   # entries the USGS says may not be landslides

# Pick ONE well-mapped region after running 01_inspect_inventory.py.
# Using a single source inventory matters: negatives are sampled only inside the area that
# inventory actually mapped, which avoids "mapped vs. never-surveyed" bias.
INVENTORY_NAMES = ["OR DOGAMI"]        # e.g. ["Some Inventory Abbreviation"]; empty = use all inventories
BBOX_LONLAT = (-124.2, 42.0, -121.5, 45.7)  # (min_lon, min_lat, max_lon, max_lat) or None
                                            # western Oregon

# ---------------- Sampling ----------------
MAX_POSITIVES = 4000        # cap for speed
NEG_RATIO = 1.0             # negatives per positive
NEG_BUFFER_M = 1000         # negatives must be farther than this from any positive
HULL_BUFFER_M = 5000        # study area = convex hull of positives + this buffer
RANDOM_SEED = 0

# ---------------- Input rasters / vectors (file names inside data/raw/) ----------------
# Any file that is missing is skipped with a warning, so you can start with a partial set.
DEM_FILE = RAW / "dem.tif"              # USGS 3DEP (meters)
AUTO_DOWNLOAD_DEM = True                # if dem.tif is missing, fetch it with py3dep (needs internet)
DEM_DOWNLOAD_RES_M = 30                 # 10, 30 or 60 use 3DEP's faster staged data
PRECIP_FILE = RAW / "prism_ppt_us_25m_2020_avg_30y/precip.tif"        # PRISM 1991-2020 annual precipitation normal
NLCD_FILE = RAW / "Annual_NLCD_LndCov_2012_CU_C1V2/nlcd.tif"            # NLCD land cover classes
CLAY_FILE = RAW / "clay.tif"            # soilgrids.org clay %
SAND_FILE = RAW / "sand.tif"            # soilgrids.org sand %
PGA_FILE = RAW / "pga.tif"              # optional: USGS seismic hazard PGA raster
FAULTS_FILE = RAW / "qfaults_SHP/Qfaults_US_Database.shp"   # USGS Quaternary fault lines (needs .shp/.shx/.dbf/.prj together)
FAULTS_LAYER = None                     # layer name if the file holds several (e.g. inside a .gdb or .gpkg)
QUAKES_CSV = RAW / "quakes.csv"         # optional: USGS ComCat export (latitude, longitude, mag)
QUAKE_MIN_MAG = 3.0
QUAKE_RADIUS_M = 25_000

# ---------------- Factor groups (what the research question ranks) ----------------
# Columns that are not present in the dataset are ignored automatically.
FEATURE_GROUPS = {
    "terrain":    ["slope", "elev", "aspect_sin", "aspect_cos", "curv"],
    "land_cover": ["lc_shrub_grass", "lc_developed", "lc_agriculture", "lc_wetland", "lc_barren"],
    "soil":       ["clay", "sand"],
    "rainfall":   ["rain"],
    "seismic":    ["fault_dist_km", "quake_count", "pga"],
}
# NLCD classes -> coarse groups (forest is the reference class and is left out of the model)
NLCD_GROUPS = {
    "lc_developed": [21, 22, 23, 24],
    "lc_barren": [31],
    "lc_forest": [41, 42, 43],
    "lc_shrub_grass": [51, 52, 71, 72, 73, 74],
    "lc_agriculture": [81, 82],
    "lc_wetland": [90, 95],
}
