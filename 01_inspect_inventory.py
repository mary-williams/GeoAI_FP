"""Stage 1: look at the USGS inventory and decide which region/inventory to study.

Prints, per source inventory: number of records, number at/above MIN_CONFIDENCE and the
lon/lat extent.
From this we chose to pick Oregon because it was among the regions with > 1,000 usable records and varied terrain.
We then set INVENTORY_NAMES and BBOX_LONLAT (latter optional) in config.py.
"""
import pandas as pd
import config as C


def load_inventory():
    df = pd.read_csv(C.INVENTORY_CSV, low_memory=False)
    df = df.dropna(subset=["Lat_N", "Lon_W"])
    lon = df["Lon_W"].astype(float)
    if (lon > 0).mean() > 0.5:  # some exports store west longitude as positive
        lon = -lon
    df["lon"], df["lat"] = lon, df["Lat_N"].astype(float)
    return df


def filter_inventory(df):
    df = df[pd.to_numeric(df["Confidence"], errors="coerce") >= C.MIN_CONFIDENCE]
    if "LS_Type" in df.columns:
        t = df["LS_Type"].fillna("").str.lower()
        for w in C.EXCLUDE_LS_TYPE_WORDS:
            df = df[~t.loc[df.index].str.contains(w)]
    if C.INVENTORY_NAMES:
        df = df[df["Inventory"].isin(C.INVENTORY_NAMES)]
    if C.BBOX_LONLAT:
        x0, y0, x1, y1 = C.BBOX_LONLAT
        df = df[df.lon.between(x0, x1) & df.lat.between(y0, y1)]
    return df


if __name__ == "__main__":
    df = load_inventory()
    print(f"Total records with coordinates: {len(df):,}")
    print("Columns:", list(df.columns))
    df["usable"] = pd.to_numeric(df["Confidence"], errors="coerce") >= C.MIN_CONFIDENCE
    g = df.groupby("Inventory").agg(
        n=("lon", "size"), n_usable=("usable", "sum"),
        lon_min=("lon", "min"), lon_max=("lon", "max"),
        lat_min=("lat", "min"), lat_max=("lat", "max"),
    ).sort_values("n_usable", ascending=False)
    pd.set_option("display.width", 200, "display.max_rows", 60)
    print("\nTop inventories by usable record count:")
    print(g.head(30).round(2))
    g.to_csv(C.RESULTS / "inventory_summary.csv")
    print("\nSaved results/inventory_summary.csv")
    print("Next: set INVENTORY_NAMES / BBOX_LONLAT in config.py, then run 02_build_dataset.py")
