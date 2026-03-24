"""
DroughtPredictionModel/datafetch/feature_engineer.py
======================================================
Reads raw NetCDF files and produces the feature DataFrame
expected by train.py (the fixed dual-head LSTM pipeline).

ERA5 note
---------
The downloaded ERA5 zip contained 8 files split by data stream.
We use only the two deterministic monthly files:
  data_stream-mnth_stepType-avgas.nc  -> tp  (precipitation)
  data_stream-mnth_stepType-avgua.nc  -> t2m (temperature)
located in:
  data/raw/era5/monthly/extracted/

evaporation and runoff were not in the original download.
AET  -> Hargreaves proxy
drainage -> 15% of rainfall proxy
Re-run cdapicall.py to get a complete ERA5 file with all variables.

Output columns
--------------
  rainfall_avg, AET, drainage, H,
  soil_moisture, SMA_1, SMA_3, SMA_6, GWA,
  month_sin, month_cos,
  NDVI, NDVI_anomaly         (if MODIS data available)
  water_demand, water_stress (if WorldPop data available)
  DSI_score, drought_class
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# Optional feature modules — imported lazily so pipeline works without them
def _try_import_ndvi():
    try:
        from datafetch.modis.modis_ndvi_fetch import build_ndvi_dataframe
        return build_ndvi_dataframe
    except ImportError:
        return None

def _try_import_worldpop():
    try:
        from datafetch.worldpop.worldpop_fetch import build_water_demand_series
        return build_water_demand_series
    except ImportError:
        return None

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Paths
# feature_engineer.py sits at:
#   DroughtPredictionModel/datafetch/feature_engineer.py
# _HERE.parent = DroughtPredictionModel  <-- PROJECT_ROOT
# ─────────────────────────────────────────────
_HERE        = Path(__file__).resolve().parent   # datafetch/
PROJECT_ROOT = _HERE.parent                      # DroughtPredictionModel/

ERA5_DIR      = PROJECT_ROOT / "data" / "raw" / "era5" / "monthly"
ERA5_EXTRACTED = ERA5_DIR / "extracted"

# After re-download via cdapicall.py these two files will contain real values.
# Falls back to the original extracted zip files if the new downloads don't exist yet.
def _find_era5_file(primary_name: str, fallback_name: str) -> Path:
    primary  = ERA5_DIR / primary_name
    fallback = ERA5_EXTRACTED / fallback_name
    if primary.exists():
        return primary
    if fallback.exists():
        log.warning("Using fallback ERA5 file: %s", fallback.name)
        return fallback
    raise FileNotFoundError(
        f"Neither {primary} nor {fallback} found. Run cdapicall.py first."
    )

# These are resolved at call time inside build_features() so the
# fallback logic runs after logging is initialised
ERA5_TP_PRIMARY   = "era5_precip_temp_2010_2026.nc"
ERA5_TP_FALLBACK  = "data_stream-mnth_stepType-avgas.nc"
ERA5_ER_PRIMARY   = "era5_evap_runoff_2010_2026.nc"
ERA5_ER_FALLBACK  = None   # no fallback for evap/runoff — proxies used instead
SOIL_DIR      = PROJECT_ROOT / "data" / "raw" / "soil_moisture" / "monthly"

# Depth of each ERA5-Land soil layer in metres
LAYER_DEPTHS = np.array([0.07, 0.21, 0.72, 1.89])


# ─────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────
def _spatial_mean(ds: xr.Dataset) -> xr.Dataset:
    """Weighted spatial mean over latitude/longitude. Drops ensemble dim if present."""
    # Drop ensemble member dimension if present (we want deterministic mean)
    if "number" in ds.dims:
        ds = ds.mean(dim="number")

    weights = np.cos(np.deg2rad(ds.latitude))
    return ds.weighted(weights).mean(dim=["latitude", "longitude"])


def _to_period_df(ds: xr.Dataset, var: str) -> pd.DataFrame:
    """Convert a spatially-averaged dataset variable to a monthly-period DataFrame."""
    df = ds[[var]].to_dataframe().reset_index()
    # CDS uses 'valid_time' or 'time'
    time_col = "valid_time" if "valid_time" in df.columns else "time"
    df = df.rename(columns={time_col: "time"})
    df["time"] = pd.to_datetime(df["time"]).dt.to_period("M")
    return df[["time", var]].copy()


# ─────────────────────────────────────────────
# 1. ERA5 LOADER
# ─────────────────────────────────────────────
def _load_era5(pt_file: Path, er_file: Path = None) -> pd.DataFrame:
    """
    Loads ERA5 climate variables.
    pt_file : precip+temp file (required)
    er_file : evap+runoff file (optional — uses proxies if None or missing)
    Returns DataFrame with columns: time, rainfall_mm, temp_c,
    and optionally evaporation_mm, runoff_mm
    """
    log.info("Loading ERA5 precip+temp from : %s", pt_file.name)
    if not pt_file.exists():
        raise FileNotFoundError(f"ERA5 precip+temp file not found: {pt_file}")

    ds_pt  = xr.open_dataset(pt_file, engine="netcdf4")
    ds_pt  = _spatial_mean(ds_pt)

    # Normalise variable names
    rename = {}
    for tgt, opts in {"tp": ["tp","total_precipitation"],
                       "t2m": ["t2m","2m_temperature"]}.items():
        for o in opts:
            if o in ds_pt:
                rename[o] = tgt
                break
    ds_pt = ds_pt.rename(rename)

    df_tp  = _to_period_df(ds_pt, "tp")
    df_t2m = _to_period_df(ds_pt, "t2m")
    df = pd.merge(df_tp, df_t2m, on="time", how="inner")

    days_in_month     = df["time"].dt.days_in_month
    df["rainfall_mm"] = (df["tp"]  * 1000 * days_in_month).clip(lower=0)
    df["temp_c"]      = df["t2m"] - 273.15
    df = df[["time", "rainfall_mm", "temp_c"]].copy()

    # Load evaporation + runoff if available
    if er_file is not None and er_file.exists():
        log.info("Loading ERA5 evap+runoff from  : %s", er_file.name)
        ds_er = xr.open_dataset(er_file, engine="netcdf4")
        ds_er = _spatial_mean(ds_er)
        rename_er = {}
        for tgt, opts in {"e": ["e","total_evaporation"],
                           "sro": ["sro","surface_runoff"]}.items():
            for o in opts:
                if o in ds_er:
                    rename_er[o] = tgt
                    break
        ds_er = ds_er.rename(rename_er)
        if "e" in ds_er:
            df_e  = _to_period_df(ds_er, "e")
            df    = pd.merge(df, df_e, on="time", how="left")
            df["evaporation_mm"] = df["e"].abs() * 1000 * days_in_month
            df.drop(columns=["e"], inplace=True)
            log.info("  Real evaporation loaded")
        if "sro" in ds_er:
            df_r  = _to_period_df(ds_er, "sro")
            df    = pd.merge(df, df_r, on="time", how="left")
            df["runoff_mm"] = df["sro"] * 1000 * days_in_month
            df.drop(columns=["sro"], inplace=True)
            log.info("  Real surface runoff loaded")
    else:
        log.warning("ERA5 evap+runoff file not found — AET and drainage will use proxies")

    log.info("  ERA5 loaded: %d months  (%.0f – %.0f mm/month rainfall range)",
             len(df), df["rainfall_mm"].min(), df["rainfall_mm"].max())
    return df


# ─────────────────────────────────────────────
# 2. SOIL MOISTURE LOADER
# ─────────────────────────────────────────────
def _load_soil_moisture(soil_dir: Path) -> pd.DataFrame:
    """
    Reads from extracted/soil_moisture_YYYY/data_stream-moda.nc files.
    Returns DataFrame with columns: time, soil_moisture_raw (mm)
    """
    extracted = soil_dir / "extracted"
    files = sorted(extracted.glob("soil_moisture_*/data_stream-moda.nc"))
    if not files:
        raise FileNotFoundError(f"No extracted soil moisture files found in: {extracted}")

    log.info("Opening %d extracted soil moisture files...", len(files))

    datasets = []
    for f in files:
        try:
            ds = xr.open_dataset(f, engine="netcdf4")
            datasets.append(ds)
        except Exception as exc:
            log.warning("  Skipping %s — %s", f.parent.name, exc)

    if not datasets:
        raise RuntimeError("All soil moisture files failed to open.")

    # Rename valid_time -> time on each dataset before concat so all
    # datasets share the same dimension name and concat aligns correctly
    renamed = []
    for ds in datasets:
        if "valid_time" in ds.dims and "time" not in ds.dims:
            ds = ds.rename({"valid_time": "time"})
        renamed.append(ds)

    ds_all = xr.concat(renamed, dim="time").sortby("time")

    # Normalise variable names
    layer_map = {}
    for target, options in {
        "swvl1": ["swvl1", "volumetric_soil_water_layer_1"],
        "swvl2": ["swvl2", "volumetric_soil_water_layer_2"],
        "swvl3": ["swvl3", "volumetric_soil_water_layer_3"],
        "swvl4": ["swvl4", "volumetric_soil_water_layer_4"],
    }.items():
        for opt in options:
            if opt in ds_all:
                layer_map[opt] = target
                break

    ds_all = ds_all.rename(layer_map)
    ds_mean = _spatial_mean(ds_all)

    available = [v for v in ["swvl1", "swvl2", "swvl3", "swvl4"] if v in ds_mean]
    df = ds_mean[available].to_dataframe().reset_index()

    # After rename above, time column is always "time"
    df["time"] = pd.to_datetime(df["time"]).dt.to_period("M")

    total_depth = sum(LAYER_DEPTHS[i]
                      for i, v in enumerate(["swvl1","swvl2","swvl3","swvl4"])
                      if v in available)

    df["soil_moisture_raw"] = sum(
        df[v] * LAYER_DEPTHS[i]
        for i, v in enumerate(["swvl1","swvl2","swvl3","swvl4"])
        if v in available
    ) / total_depth * 1000  # m3/m3 -> mm

    df = df[["time", "soil_moisture_raw"]].copy()

    log.info("  Soil moisture loaded: %d months", len(df))
    return df


# ─────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────
def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("time").reset_index(drop=True)

    df["rainfall_avg"] = df["rainfall_mm"].clip(lower=0)

    # AET — Hargreaves proxy (evaporation not in current ERA5 download)
    log.warning("Using Hargreaves AET proxy — re-download ERA5 with evaporation for real values")
    df["AET"] = (
        0.0023 * (df["temp_c"] + 17.8)
        * (8 ** 0.5) * 15
        * (df["rainfall_avg"] / 120).clip(0, 1)
    )

    # Drainage — 15% proxy (runoff not in current ERA5 download)
    log.warning("Using 15%% rainfall drainage proxy — re-download ERA5 with surface_runoff for real values")
    df["drainage"] = (df["rainfall_avg"] * 0.15).clip(lower=0)

    # Human water usage
    month_num = df["time"].dt.month.astype(float)
    df["H"] = 12 + 4 * np.sin(2 * np.pi * (month_num - 5) / 12)

    # Soil moisture
    df["soil_moisture"] = df["soil_moisture_raw"].clip(lower=0)

    # Anomalies
    sm = df["soil_moisture"]
    long_run_mean = sm.mean()
    df["SMA_1"] = sm.diff(1).fillna(0)
    df["SMA_3"] = sm.rolling(3, min_periods=1).mean() - long_run_mean
    df["SMA_6"] = sm.rolling(6, min_periods=1).mean() - long_run_mean
    df["GWA"]   = df["SMA_6"] * 0.4

    # ── NDVI (vegetation stress) ──
    # Merged in from MODIS if available; otherwise filled with rolling mean proxy
    if "NDVI" not in df.columns:
        log.warning("NDVI not available — using soil_moisture proxy for vegetation stress")
        # Proxy: normalise soil moisture to 0-1 range as vegetation stress indicator
        sm_min = df["soil_moisture"].min()
        sm_max = df["soil_moisture"].max()
        df["NDVI"] = (df["soil_moisture"] - sm_min) / (sm_max - sm_min + 1e-8) * 0.6 + 0.2
    if "NDVI_anomaly" not in df.columns:
        long_run_ndvi = df["NDVI"].rolling(12, min_periods=3).mean()
        df["NDVI_anomaly"] = (df["NDVI"] - long_run_ndvi).fillna(0)

    # ── Water demand and stress ──
    if "water_demand" not in df.columns or "water_stress" not in df.columns:
        build_demand = _try_import_worldpop()
        if build_demand is not None and "time" in df.columns:
            demand_df = build_demand(df["time"], df["rainfall_avg"], df["AET"])
            df = pd.merge(df, demand_df, on="time", how="left")
            log.info("Water demand features merged from WorldPop")
        else:
            log.warning("WorldPop not available — using synthetic water demand proxy")
            # Synthetic proxy: seasonal demand pattern based on month
            month_num = df["time"].dt.month.astype(float) if "time" in df.columns                         else pd.Series(range(len(df))) % 12 + 1
            seasonal = 12 + 6 * np.sin(2 * np.pi * (month_num - 4) / 12)
            df["water_demand"] = seasonal
            df["water_stress"]  = (df["rainfall_avg"] /
                                   (df["AET"] + df["water_demand"] + 1e-8)).clip(0, 5)

    # Cyclic month encoding
    df["month_sin"] = np.sin(2 * np.pi * (month_num - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (month_num - 1) / 12)

    # DSI score
    raw_dsi = df["rainfall_avg"] - df["AET"] - df["drainage"] - df["H"]
    mu, sigma = raw_dsi.mean(), raw_dsi.std()
    df["DSI_score"] = 10 * np.tanh((raw_dsi - mu) / (sigma + 1e-8))

    # Drought class
    df["drought_class"] = np.where(
        df["DSI_score"] < -7, 2,
        np.where(df["DSI_score"] < -3, 1, 0)
    ).astype(int)

    return df


# ─────────────────────────────────────────────
# 4. PUBLIC ENTRY POINT
# ─────────────────────────────────────────────
def build_features(
    soil_dir: Path = SOIL_DIR,
    drop_incomplete: bool = True,
) -> pd.DataFrame:
    """
    Full pipeline: load -> merge -> engineer -> validate.
    Returns a DataFrame ready to drop into train.py as load_data() replacement.
    Automatically uses real evap/runoff if available, proxies otherwise.
    """
    pt_file = _find_era5_file(ERA5_TP_PRIMARY, ERA5_TP_FALLBACK)
    er_file = ERA5_DIR / ERA5_ER_PRIMARY   # None-safe: passed to _load_era5

    log.info("PROJECT_ROOT  : %s", PROJECT_ROOT)
    log.info("ERA5 pt file  : %s", pt_file)
    log.info("ERA5 er file  : %s", er_file)
    log.info("Soil dir      : %s", soil_dir)

    era5_df = _load_era5(pt_file, er_file)
    soil_df = _load_soil_moisture(soil_dir)

    df = pd.merge(era5_df, soil_df, on="time", how="inner")
    log.info("Merged ERA5+soil: %d months (%s -> %s)",
             len(df), df["time"].min(), df["time"].max())

    # Merge NDVI if available
    build_ndvi = _try_import_ndvi()
    if build_ndvi is not None:
        try:
            ndvi_df = build_ndvi()
            if not ndvi_df.empty:
                df = pd.merge(df, ndvi_df[["time","NDVI","NDVI_anomaly"]],
                              on="time", how="left")
                ndvi_ok = df["NDVI"].notna().sum()
                log.info("NDVI merged: %d/%d months have real values", ndvi_ok, len(df))
            else:
                log.warning("NDVI DataFrame empty — will use proxy")
        except Exception as e:
            log.warning("NDVI merge failed (%s) — will use proxy", e)

    df = _engineer_features(df)

    final_cols = [
        "time",
        "rainfall_avg", "AET", "drainage", "H",
        "soil_moisture", "SMA_1", "SMA_3", "SMA_6",
        "GWA", "month_sin", "month_cos",
        "NDVI", "NDVI_anomaly",
        "water_demand", "water_stress",
        "DSI_score", "drought_class",
    ]
    df = df[[c for c in final_cols if c in df.columns]].copy()

    if drop_incomplete:
        before = len(df)
        df.dropna(inplace=True)
        if before - len(df):
            log.info("Dropped %d NaN rows (rolling warm-up)", before - len(df))

    log.info("Final dataset : %d rows x %d columns", len(df), len(df.columns))
    log.info("Class balance :\n%s", df["drought_class"].value_counts().to_string())

    if len(df) < 24:
        log.warning("Only %d rows — check NetCDF files loaded correctly.", len(df))

    return df.reset_index(drop=True)


# ─────────────────────────────────────────────
# 5. STANDALONE SANITY CHECK
# ─────────────────────────────────────────────
if __name__ == "__main__":
    df = build_features()
    print("\nSample (first 5 rows):")
    print(df.head().to_string())
    print(f"\nShape  : {df.shape}")
    print(f"Dtypes :\n{df.dtypes.to_string()}")