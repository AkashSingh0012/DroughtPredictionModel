"""
DroughtPredictionModel/datafetch/modis/modis_ndvi_fetch.py
===========================================================
Downloads monthly NDVI for India using NASA AppEEARS API.
AppEEARS returns pre-averaged CSV data — no raster download needed.
Total data size: ~500KB instead of ~41GB.

Setup
-----
Uses the same NASA Earthdata credentials as earthaccess.
Credentials are read from C:\\Users\\<user>\\_netrc (already saved).

Output
------
  data/raw/ndvi/monthly/ndvi_monthly.csv
  Columns: time, NDVI, NDVI_anomaly

Usage
-----
  python modis_ndvi_fetch.py          # submit + poll + download
  python modis_ndvi_fetch.py --status # check existing request status
"""

import argparse
import json
import logging
import netrc
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
_HERE        = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parents[1]   # DroughtPredictionModel/
NDVI_DIR     = PROJECT_ROOT / "data" / "raw" / "ndvi" / "monthly"
NDVI_DIR.mkdir(parents=True, exist_ok=True)

NDVI_CSV        = NDVI_DIR / "ndvi_monthly.csv"
REQUEST_ID_FILE = NDVI_DIR / "appears_request_id.txt"

# ─────────────────────────────────────────────
# AppEEARS config
# ─────────────────────────────────────────────
APPEARS_URL  = "https://appeears.earthdatacloud.nasa.gov/api"
START_DATE   = "01-01-2010"   # MM-DD-YYYY
END_DATE     = f"12-31-{datetime.now().year - 1}"

# India bounding box as GeoJSON polygon
INDIA_GEOJSON = {
    "type": "FeatureCollection",
    "features": [{
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [65, 5], [98, 5], [98, 35], [65, 35], [65, 5]
            ]]
        },
        "properties": {"name": "India"}
    }]
}

# MOD13A3 v061 — 1km monthly NDVI, global
PRODUCT_LAYER = [{"layer": "_1_km_monthly_NDVI", "product": "MOD13A3.061"}]


# ─────────────────────────────────────────────
# Auth
# ─────────────────────────────────────────────
def _get_credentials() -> tuple:
    """Read NASA Earthdata credentials from _netrc file."""
    netrc_path = Path.home() / "_netrc"
    if not netrc_path.exists():
        netrc_path = Path.home() / ".netrc"
    if not netrc_path.exists():
        raise FileNotFoundError(
            "No _netrc file found. Run modis_ndvi_fetch.py with earthaccess first "
            "to save credentials, or create C:\\Users\\<user>\\_netrc manually."
        )
    n = netrc.netrc(str(netrc_path))
    auth = n.authenticators("urs.earthdata.nasa.gov")
    if not auth:
        raise ValueError("No earthdata.nasa.gov entry in _netrc")
    username, _, password = auth
    return username, password


def _get_token(username: str, password: str) -> str:
    """Obtain AppEEARS bearer token."""
    resp = requests.post(
        f"{APPEARS_URL}/login",
        auth=(username, password),
        timeout=30,
    )
    resp.raise_for_status()
    token = resp.json()["token"]
    log.info("AppEEARS token obtained")
    return token


# ─────────────────────────────────────────────
# Submit request
# ─────────────────────────────────────────────
def submit_request(token: str) -> str:
    """Submit an area-average request to AppEEARS. Returns task_id."""
    task = {
        "task_type": "area",
        "task_name": "India_NDVI_monthly",
        "params": {
            "dates": [{"startDate": START_DATE, "endDate": END_DATE}],
            "layers": PRODUCT_LAYER,
            "output": {"format": {"type": "geotiff"}, "projection": "geographic"},
            "geo": INDIA_GEOJSON,
            "format": "csv",     # request CSV output
        }
    }

    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    resp    = requests.post(f"{APPEARS_URL}/task", json=task, headers=headers, timeout=60)
    resp.raise_for_status()
    task_id = resp.json()["task_id"]
    log.info("AppEEARS task submitted: %s", task_id)

    # Save task_id for later status checks
    REQUEST_ID_FILE.write_text(task_id)
    return task_id


# ─────────────────────────────────────────────
# Poll status
# ─────────────────────────────────────────────
def poll_status(token: str, task_id: str,
                max_wait_min: int = 60) -> bool:
    """
    Polls AppEEARS until task completes or times out.
    Returns True if completed successfully.
    """
    headers  = {"Authorization": f"Bearer {token}"}
    deadline = time.time() + max_wait_min * 60
    interval = 30

    log.info("Polling AppEEARS task %s (max wait: %d min)...", task_id, max_wait_min)

    while time.time() < deadline:
        resp   = requests.get(f"{APPEARS_URL}/task/{task_id}",
                              headers=headers, timeout=30)
        resp.raise_for_status()
        status = resp.json().get("status", "unknown")
        pct    = resp.json().get("progress", {}).get("percent", 0)
        log.info("  Status: %-15s  Progress: %s%%", status, pct)

        if status == "done":
            log.info("Task complete.")
            return True
        if status in ("error", "cancelled"):
            log.error("Task failed with status: %s", status)
            return False

        time.sleep(interval)

    log.warning("Timed out waiting for AppEEARS task")
    return False


# ─────────────────────────────────────────────
# Download results
# ─────────────────────────────────────────────
def download_results(token: str, task_id: str) -> Path:
    """Downloads the CSV result file from AppEEARS."""
    headers = {"Authorization": f"Bearer {token}"}

    # List files in completed task
    resp = requests.get(f"{APPEARS_URL}/bundle/{task_id}",
                        headers=headers, timeout=30)
    resp.raise_for_status()
    files = resp.json().get("files", [])

    csv_files = [f for f in files if f["file_name"].endswith(".csv")
                 and "NDVI" in f["file_name"]]

    if not csv_files:
        # Fall back to any CSV
        csv_files = [f for f in files if f["file_name"].endswith(".csv")]

    if not csv_files:
        log.error("No CSV files found in AppEEARS results. Files: %s",
                  [f["file_name"] for f in files])
        raise RuntimeError("No CSV in AppEEARS bundle")

    target = csv_files[0]
    out_path = NDVI_DIR / target["file_name"]

    log.info("Downloading %s...", target["file_name"])
    dl_resp = requests.get(
        f"{APPEARS_URL}/bundle/{task_id}/{target['file_id']}",
        headers=headers, stream=True, timeout=120,
    )
    dl_resp.raise_for_status()

    with open(out_path, "wb") as f:
        for chunk in dl_resp.iter_content(chunk_size=8192):
            f.write(chunk)

    log.info("Saved to %s (%.1f KB)", out_path.name, out_path.stat().st_size / 1024)
    return out_path


# ─────────────────────────────────────────────
# Process CSV → monthly timeseries
# ─────────────────────────────────────────────
def process_appears_csv(csv_path: Path) -> pd.DataFrame:
    """
    Converts AppEEARS area-average CSV to a clean monthly DataFrame.
    Returns DataFrame with columns: time, NDVI, NDVI_anomaly
    """
    df_raw = pd.read_csv(csv_path)
    log.info("AppEEARS CSV columns: %s", list(df_raw.columns))

    # Find date and NDVI columns
    date_col = next((c for c in df_raw.columns if "Date" in c or "date" in c), None)
    ndvi_col = next((c for c in df_raw.columns if "NDVI" in c.upper()), None)

    if not date_col or not ndvi_col:
        raise ValueError(
            f"Cannot find Date/NDVI columns in {csv_path.name}.\n"
            f"Available columns: {list(df_raw.columns)}"
        )

    df = df_raw[[date_col, ndvi_col]].copy()
    df.columns = ["date", "NDVI_raw"]

    # MODIS NDVI scale: values are stored ×10000
    df["NDVI"] = pd.to_numeric(df["NDVI_raw"], errors="coerce") / 10000.0
    df["NDVI"] = df["NDVI"].where((df["NDVI"] >= -0.2) & (df["NDVI"] <= 1.0))

    df["time"] = pd.to_datetime(df["date"]).dt.to_period("M")

    # Monthly mean (AppEEARS may return multiple pixels per month)
    df = df.groupby("time")["NDVI"].mean().reset_index()
    df = df.sort_values("time").reset_index(drop=True)

    # NDVI anomaly
    long_run = df["NDVI"].rolling(12, min_periods=3).mean()
    df["NDVI_anomaly"] = (df["NDVI"] - long_run).fillna(0)

    # Save clean CSV
    df_save = df.copy()
    df_save["time"] = df_save["time"].astype(str)
    df_save.to_csv(NDVI_CSV, index=False)
    log.info("Saved clean NDVI timeseries: %d months → %s", len(df), NDVI_CSV.name)
    return df


# ─────────────────────────────────────────────
# Public API (used by feature_engineer.py)
# ─────────────────────────────────────────────
def build_ndvi_dataframe(ndvi_dir: Path = NDVI_DIR) -> pd.DataFrame:
    """
    Returns clean monthly NDVI DataFrame.
    Loads from cached CSV if available, otherwise returns empty DataFrame.
    """
    csv = ndvi_dir / "ndvi_monthly.csv"
    if csv.exists():
        log.info("Loading cached NDVI from %s", csv.name)
        df = pd.read_csv(csv)
        df["time"] = pd.PeriodIndex(df["time"], freq="M")
        return df[["time", "NDVI", "NDVI_anomaly"]]

    log.warning("NDVI CSV not found — run modis_ndvi_fetch.py to download")
    return pd.DataFrame(columns=["time", "NDVI", "NDVI_anomaly"])


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download MODIS NDVI for India via NASA AppEEARS"
    )
    parser.add_argument("--status", action="store_true",
                        help="Check status of existing AppEEARS request")
    parser.add_argument("--download-only", action="store_true",
                        help="Download results of a completed request (skips submit+poll)")
    parser.add_argument("--process-only", type=str, default=None,
                        metavar="CSV_PATH",
                        help="Process an already-downloaded AppEEARS CSV file")
    args = parser.parse_args()

    # Process existing CSV directly
    if args.process_only:
        df = process_appears_csv(Path(args.process_only))
        print(f"Processed {len(df)} months of NDVI")
        print(df.head())
        exit(0)

    # Get credentials and token
    username, password = _get_credentials()
    token = _get_token(username, password)

    # Load existing task_id if available
    task_id = REQUEST_ID_FILE.read_text().strip() if REQUEST_ID_FILE.exists() else None

    if args.status:
        if not task_id:
            print("No existing AppEEARS request found.")
        else:
            headers = {"Authorization": f"Bearer {token}"}
            resp = requests.get(f"{APPEARS_URL}/task/{task_id}", headers=headers)
            info = resp.json()
            print(f"Task ID : {task_id}")
            print(f"Status  : {info.get('status')}")
            print(f"Progress: {info.get('progress', {}).get('percent', 'N/A')}%")
        exit(0)

    if not args.download_only or not task_id:
        # Submit new request
        task_id = submit_request(token)
        log.info("Task ID saved to %s", REQUEST_ID_FILE)
        log.info("AppEEARS processes requests asynchronously.")
        log.info("This typically takes 10-60 minutes depending on queue.")

    # Poll until done
    success = poll_status(token, task_id, max_wait_min=90)

    if success:
        csv_path = download_results(token, task_id)
        df = process_appears_csv(csv_path)
        print(f"\nNDVI timeseries: {len(df)} months")
        print(f"Range : {df['time'].min()} → {df['time'].max()}")
        print(f"NDVI  : mean={df['NDVI'].mean():.3f}  std={df['NDVI'].std():.3f}")
        print(df.head())
    else:
        log.error("Task did not complete. Re-run with --status to check later.")
        log.info("Once complete, run with --download-only to fetch results.")

"""
DroughtPredictionModel/datafetch/modis/modis_ndvi_fetch.py
===========================================================
Downloads monthly mean NDVI for India using Google Earth Engine.
Returns a small CSV (~50KB) instead of raster tiles.

Setup (one time)
----------------
1. Register at https://code.earthengine.google.com/
   Sign in with Google → Register → Unpaid usage → Academia/Research

2. Install client:
   pip install earthengine-api

3. Authenticate (opens browser):
   python -c "import ee; ee.Authenticate()"

Usage
-----
  python modis_ndvi_fetch.py              # fetch all years
  python modis_ndvi_fetch.py --start 2020 --end 2025
"""
'''
import argparse
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Paths
# modis_ndvi_fetch.py is at:
#   DroughtPredictionModel/datafetch/modis/modis_ndvi_fetch.py
# parents[0]=modis  parents[1]=datafetch  parents[2]=DroughtPredictionModel
# ─────────────────────────────────────────────
_HERE        = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parents[2]
NDVI_DIR     = PROJECT_ROOT / "data" / "raw" / "ndvi" / "monthly"
NDVI_CSV     = NDVI_DIR / "ndvi_monthly.csv"
NDVI_DIR.mkdir(parents=True, exist_ok=True)

START_YEAR = 2010
END_YEAR   = datetime.now().year - 1

# India bounding box
INDIA_BBOX = [65, 5, 98, 35]   # [West, South, East, North]


# ─────────────────────────────────────────────
# GEE fetch
# ─────────────────────────────────────────────
def fetch_ndvi_gee(start_year: int = START_YEAR,
                   end_year:   int = END_YEAR) -> pd.DataFrame:
    """
    Fetches monthly mean NDVI for India from MODIS MOD13A3 via GEE.
    Returns DataFrame with columns: time (Period), NDVI
    """
    try:
        import ee
    except ImportError:
        raise ImportError(
            "earthengine-api not installed.\n"
            "Run: pip install earthengine-api"
        )

    log.info("Initialising Google Earth Engine...")
    try:
        ee.Initialize(project="ee-drought-prediction")
    except Exception:
        # Fall back to default project
        try:
            ee.Initialize()
        except Exception as e:
            raise RuntimeError(
                f"GEE initialisation failed: {e}\n"
                "Run: python -c \"import ee; ee.Authenticate()\" first."
            )

    # India geometry
    india = ee.Geometry.Rectangle(INDIA_BBOX)

    log.info("Fetching MODIS MOD13A3 NDVI %d–%d for India...", start_year, end_year)

    # MODIS Terra Vegetation Indices Monthly Global 1km
    collection = (
        ee.ImageCollection("MODIS/061/MOD13A3")
        .select("NDVI")
        .filterDate(f"{start_year}-01-01", f"{end_year}-12-31")
        .filterBounds(india)
    )

    # Compute monthly mean over India for each image
    def image_mean(image):
        mean = image.reduceRegion(
            reducer   = ee.Reducer.mean(),
            geometry  = india,
            scale     = 1000,    # 1km native resolution
            maxPixels = 1e9,
            bestEffort = True,
        )
        return ee.Feature(None, {
            "date": image.date().format("YYYY-MM"),
            "NDVI": mean.get("NDVI"),
        })

    features   = collection.map(image_mean)
    feature_list = features.getInfo()["features"]

    records = []
    for f in feature_list:
        props = f["properties"]
        ndvi_raw = props.get("NDVI")
        if ndvi_raw is None:
            continue
        # MODIS NDVI scale factor: ×0.0001
        ndvi = float(ndvi_raw) * 0.0001
        if ndvi < -0.2 or ndvi > 1.0:
            continue
        records.append({
            "date": props["date"],
            "NDVI": round(ndvi, 4),
        })

    if not records:
        raise RuntimeError("No NDVI data returned from GEE — check authentication and date range")

    df = pd.DataFrame(records)
    df["time"] = pd.to_datetime(df["date"]).dt.to_period("M")
    df = df.sort_values("time").reset_index(drop=True)
    df = df[["time", "NDVI"]]

    log.info("Fetched %d months of NDVI (%.3f – %.3f)",
             len(df), df["NDVI"].min(), df["NDVI"].max())
    return df


# ─────────────────────────────────────────────
# Post-processing
# ─────────────────────────────────────────────
def add_anomaly(df: pd.DataFrame) -> pd.DataFrame:
    """Adds NDVI_anomaly column (deviation from 12-month rolling mean)."""
    long_run = df["NDVI"].rolling(12, min_periods=3).mean()
    df["NDVI_anomaly"] = (df["NDVI"] - long_run).fillna(0).round(4)
    return df


def save_csv(df: pd.DataFrame) -> None:
    df_save = df.copy()
    df_save["time"] = df_save["time"].astype(str)
    df_save.to_csv(NDVI_CSV, index=False)
    log.info("Saved NDVI timeseries to %s (%d months)", NDVI_CSV.name, len(df))


# ─────────────────────────────────────────────
# Public API (used by feature_engineer.py)
# ─────────────────────────────────────────────
def build_ndvi_dataframe(ndvi_dir: Path = NDVI_DIR) -> pd.DataFrame:
    """
    Returns monthly NDVI DataFrame. Loads from CSV cache if available.
    Called automatically by feature_engineer.py — no need to run manually.
    """
    csv = ndvi_dir / "ndvi_monthly.csv"
    if csv.exists():
        log.info("Loading cached NDVI from %s", csv.name)
        df = pd.read_csv(csv)
        df["time"] = pd.PeriodIndex(df["time"], freq="M")
        return df[["time", "NDVI", "NDVI_anomaly"]]

    log.warning(
        "NDVI CSV not found at %s\n"
        "Run modis_ndvi_fetch.py to download NDVI data.\n"
        "Using proxy until then.", csv
    )
    return pd.DataFrame(columns=["time", "NDVI", "NDVI_anomaly"])


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fetch monthly MODIS NDVI for India via Google Earth Engine"
    )
    parser.add_argument("--start", type=int, default=START_YEAR,
                        help=f"Start year (default: {START_YEAR})")
    parser.add_argument("--end",   type=int, default=END_YEAR,
                        help=f"End year (default: {END_YEAR})")
    parser.add_argument("--project", type=str, default=None,
                        help="GEE cloud project ID (optional)")
    args = parser.parse_args()

    # Allow overriding GEE project
    if args.project:
        import ee
        ee.Initialize(project=args.project)

    df = fetch_ndvi_gee(args.start, args.end)
    df = add_anomaly(df)
    save_csv(df)

    print(f"\nNDVI timeseries: {len(df)} months")
    print(f"Range : {df['time'].min()} → {df['time'].max()}")
    print(f"NDVI  : mean={df['NDVI'].mean():.3f}  std={df['NDVI'].std():.3f}")
    print(f"Saved : {NDVI_CSV}")
    print(df.head(12).to_string())'''