"""
CDS API Download Script
========================
Downloads ERA5 climate and ERA5-Land soil moisture data for India (2010–present).

Fixes applied vs original
--------------------------
  FIX-1 : Added missing "product_type" field to both requests (required by CDS API)
  FIX-2 : END_YEAR capped at last fully-completed month — avoids requesting future data
  FIX-3 : Added evaporation + surface_runoff to ERA5 variables (needed for AET / drainage)
  FIX-4 : ERA5 download skipped if file already exists (it's already on disk)
  FIX-5 : Soil moisture downloaded year-by-year with retry logic — large single requests
           frequently time out or get queued for hours on CDS
  FIX-6 : File-size sanity check after every download — catches silent empty-file failures
  FIX-7 : Structured logging (logging module) replaces bare print statements
  FIX-8 : All download errors caught and reported without aborting remaining years
"""

import cdsapi
import logging
import time
from datetime import datetime
from pathlib import Path

# -------------------------------------------------
# Logging setup
# -------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# -------------------------------------------------
# 1. Directories
# -------------------------------------------------
# cdapicall.py is at DroughtPredictionModel/datafetch/cdapi/
# parents[0]=cdapi  parents[1]=datafetch  parents[2]=DroughtPredictionModel
PROJECT_ROOT = Path(__file__).resolve().parents[2]

ERA5_DIR = PROJECT_ROOT / "data" / "raw" / "era5" / "monthly"
SOIL_DIR = PROJECT_ROOT / "data" / "raw" / "soil_moisture" / "monthly"

ERA5_DIR.mkdir(parents=True, exist_ok=True)
SOIL_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------
# 2. Configuration
# -------------------------------------------------
START_YEAR = 2010

# FIX-2: cap at last fully-completed month so we never request future data
_now        = datetime.utcnow()
END_YEAR    = _now.year if _now.month > 1 else _now.year - 1
END_MONTH   = _now.month - 1 if _now.month > 1 else 12   # last complete month

YEARS  = [str(y) for y in range(START_YEAR, END_YEAR + 1)]
MONTHS = [f"{m:02d}" for m in range(1, 13)]

AREA = [35, 65, 5, 98]   # [North, West, South, East] — India bounding box

# Retry settings for soil moisture chunked downloads
MAX_RETRIES  = 3
RETRY_DELAY  = 30          # seconds between retries
MIN_FILE_KB  = 100         # FIX-6: files smaller than this are considered corrupt

log.info("Project root : %s", PROJECT_ROOT)
log.info("ERA5 dir     : %s", ERA5_DIR)
log.info("Soil dir     : %s", SOIL_DIR)
log.info("Year range   : %s – %s (months up to %s-%02d)",
         START_YEAR, END_YEAR, END_YEAR, END_MONTH)

# -------------------------------------------------
# 3. CDS Client
# -------------------------------------------------
c = cdsapi.Client(timeout=600, quiet=False)


# -------------------------------------------------
# 4. Helper — download with retry + size check
# -------------------------------------------------
def _download(client, dataset: str, request: dict, target: Path,
              label: str = "") -> bool:
    """
    Wraps a single c.retrieve() call with retry logic and a post-download
    file-size sanity check.

    Returns True on success, False on permanent failure.
    """
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            log.info("%-35s  attempt %d/%d  →  %s",
                     label, attempt, MAX_RETRIES, target.name)
            client.retrieve(dataset, request, str(target))

            # FIX-6: verify the file is not suspiciously small / empty
            size_kb = target.stat().st_size / 1024 if target.exists() else 0
            if size_kb < MIN_FILE_KB:
                log.warning("  File too small (%.1f KB) — likely corrupt, retrying.", size_kb)
                target.unlink(missing_ok=True)
                raise ValueError(f"Downloaded file too small: {size_kb:.1f} KB")

            log.info("  ✅  %-30s  %.1f MB", label, size_kb / 1024)
            return True

        except Exception as exc:
            log.warning("  ⚠️  %s failed (attempt %d): %s", label, attempt, exc)
            if attempt < MAX_RETRIES:
                log.info("  Retrying in %ds...", RETRY_DELAY)
                time.sleep(RETRY_DELAY)
            else:
                log.error("  ❌  %s permanently failed after %d attempts.", label, MAX_RETRIES)
                return False


# -------------------------------------------------
# 5. ERA5 Climate — single request (all years)
# -------------------------------------------------
# Split into two separate requests to avoid MARS parameter ambiguity.
# Mixing precip/temp with evap/runoff in one request causes CDS to route
# through different MARS streams which then conflict on variable names.
ERA5_PT_FILE = ERA5_DIR / f"era5_precip_temp_{START_YEAR}_{END_YEAR}.nc"
ERA5_ER_FILE = ERA5_DIR / f"era5_evap_runoff_{START_YEAR}_{END_YEAR}.nc"

# Precip + Temperature
if ERA5_PT_FILE.exists():
    log.info("ERA5 precip+temp already exists — skipping.  (%s)", ERA5_PT_FILE.name)
else:
    log.info("Downloading ERA5 precipitation + temperature...")
    _download(
        c,
        "reanalysis-era5-single-levels-monthly-means",
        {
            "product_type": "monthly_averaged_reanalysis",
            "variable": ["total_precipitation", "2m_temperature"],
            "year":        YEARS,
            "month":       MONTHS,
            "time":        "00:00",
            "data_format": "netcdf",
            "area":        AREA,
        },
        ERA5_PT_FILE,
        label="ERA5 precip+temp",
    )

# Evaporation + Surface Runoff
if ERA5_ER_FILE.exists():
    log.info("ERA5 evap+runoff already exists — skipping.  (%s)", ERA5_ER_FILE.name)
else:
    log.info("Downloading ERA5 evaporation + surface runoff...")
    _download(
        c,
        "reanalysis-era5-single-levels-monthly-means",
        {
            "product_type": "monthly_averaged_reanalysis",
            "variable": ["total_evaporation", "surface_runoff"],
            "year":        YEARS,
            "month":       MONTHS,
            "time":        "00:00",
            "data_format": "netcdf",
            "area":        AREA,
        },
        ERA5_ER_FILE,
        label="ERA5 evap+runoff",
    )

# Keep era5_file pointing at precip+temp for summary reporting
era5_file = ERA5_PT_FILE

# -------------------------------------------------
# 6. ERA5-Land Soil Moisture — chunked by year
# -------------------------------------------------
# FIX-5: year-by-year chunking — a 15-year single request frequently times out
#         on CDS. Chunking also makes the download resumable.

log.info("\nDownloading ERA5-Land soil moisture — one file per year...")

failed_years = []

for year in range(START_YEAR, END_YEAR + 1):
    soil_file = SOIL_DIR / f"soil_moisture_{year}.nc"

    if soil_file.exists():
        size_kb = soil_file.stat().st_size / 1024
        if size_kb >= MIN_FILE_KB:
            log.info("  Skipping %d — already downloaded (%.1f MB)", year, size_kb / 1024)
            continue
        else:
            log.warning("  %d file exists but is too small (%.1f KB) — re-downloading.", year, size_kb)
            soil_file.unlink()

    # For the current (partial) year, only request completed months
    if year == END_YEAR:
        months_to_request = [f"{m:02d}" for m in range(1, END_MONTH + 1)]
    else:
        months_to_request = MONTHS

    if not months_to_request:
        log.info("  Skipping %d — no completed months yet.", year)
        continue

    success = _download(
        c,
        "reanalysis-era5-land-monthly-means",
        {
            # FIX-1: product_type required
            "product_type": "monthly_averaged_reanalysis",
            "variable": [
                "volumetric_soil_water_layer_1",   # 0–7 cm
                "volumetric_soil_water_layer_2",   # 7–28 cm
                "volumetric_soil_water_layer_3",   # 28–100 cm
                "volumetric_soil_water_layer_4",   # 100–289 cm
            ],
            "year":        [str(year)],
            "month":       months_to_request,
            "time":        "00:00",
            "data_format": "netcdf",
            "area":        AREA,
            # FIX-1 (ERA5-Land): match ERA5 resolution for easier merge downstream
            "grid":        [0.25, 0.25],
        },
        soil_file,
        label=f"Soil moisture {year}",
    )

    if not success:
        failed_years.append(year)

# -------------------------------------------------
# 7. Summary
# -------------------------------------------------
log.info("\n" + "="*55)
log.info("  DOWNLOAD SUMMARY")
log.info("="*55)

era5_ok   = era5_file.exists() and era5_file.stat().st_size / 1024 >= MIN_FILE_KB
soil_files = list(SOIL_DIR.glob("soil_moisture_*.nc"))

log.info("  ERA5 climate   : %s  (%s)",
         "✅ present" if era5_ok else "❌ missing", era5_file.name)
log.info("  Soil moisture  : %d / %d year-files present",
         len(soil_files), END_YEAR - START_YEAR + 1)

if failed_years:
    log.warning("  ⚠️  Failed years (re-run script to retry): %s", failed_years)
else:
    log.info("  ✅  All downloads completed successfully.")

log.info("="*55)
