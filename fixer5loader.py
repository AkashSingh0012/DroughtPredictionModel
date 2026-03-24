"""
Fixes feature_engineer.py to load tp and t2m from separate files
since the new ERA5 download extracts them into individual files.

Run from anywhere:
    python fix_era5_loader.py
"""
from pathlib import Path
import ast

FE = Path(r"D:\DroughtPrediction\DroughtPredictionModel\datafetch\feature_engineer.py")
content = FE.read_text(encoding="utf-8")

# 1. Add T2M primary/fallback constants alongside TP ones
old_constants = '''ERA5_TP_PRIMARY   = "data_stream-moda_stepType-avgad.nc"
ERA5_TP_FALLBACK  = "data_stream-mnth_stepType-avgas.nc"
ERA5_ER_PRIMARY   = "era5_evap_runoff_2010_2026.nc"
ERA5_ER_FALLBACK  = None   # no fallback for evap/runoff — proxies used instead'''

new_constants = '''ERA5_TP_PRIMARY   = "data_stream-moda_stepType-avgad.nc"   # precipitation
ERA5_TP_FALLBACK  = "data_stream-mnth_stepType-avgas.nc"
ERA5_T2M_PRIMARY  = "data_stream-moda_stepType-avgua.nc"   # temperature
ERA5_T2M_FALLBACK = "data_stream-mnth_stepType-avgua.nc"
ERA5_ER_PRIMARY   = "era5_evap_runoff_2010_2026.nc"
ERA5_ER_FALLBACK  = None   # no fallback for evap/runoff — proxies used instead'''

if old_constants in content:
    content = content.replace(old_constants, new_constants)
    print("OK — T2M constants added")
else:
    print("SKIP — constants block not found (may already be updated)")

# 2. Update _load_era5 to load tp and t2m from separate files
old_loader = '''    ds_pt  = xr.open_dataset(pt_file, engine="netcdf4")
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
    df = pd.merge(df_tp, df_t2m, on="time", how="inner")'''

new_loader = '''    ds_pt = xr.open_dataset(pt_file, engine="netcdf4")
    ds_pt = _spatial_mean(ds_pt)

    # tp and t2m may be in the same file or separate files
    # Try loading tp from pt_file
    rename_pt = {}
    for tgt, opts in {"tp": ["tp", "total_precipitation"]}.items():
        for o in opts:
            if o in ds_pt:
                rename_pt[o] = tgt
                break
    ds_pt = ds_pt.rename(rename_pt)
    df_tp = _to_period_df(ds_pt, "tp")

    # Try loading t2m — first from same file, then from t2m_file if provided
    t2m_loaded = False
    if "t2m" in ds_pt or "2m_temperature" in ds_pt:
        rename_t2m = {"2m_temperature": "t2m"} if "2m_temperature" in ds_pt else {}
        ds_t2m_src = ds_pt.rename(rename_t2m)
        df_t2m = _to_period_df(ds_t2m_src, "t2m")
        t2m_loaded = True
    elif er_file is not None:
        # er_file param reused as t2m_file when passed separately
        t2m_path = er_file.parent / ERA5_T2M_PRIMARY
        if not t2m_path.exists():
            t2m_path = er_file.parent / ERA5_T2M_FALLBACK if er_file.parent != ERA5_EXTRACTED else ERA5_EXTRACTED / ERA5_T2M_FALLBACK
        if t2m_path.exists():
            log.info("Loading t2m from separate file: %s", t2m_path.name)
            ds_t2m = xr.open_dataset(t2m_path, engine="netcdf4")
            ds_t2m = _spatial_mean(ds_t2m)
            rename_t2m = {"2m_temperature": "t2m"} if "2m_temperature" in ds_t2m else {}
            ds_t2m = ds_t2m.rename(rename_t2m)
            df_t2m = _to_period_df(ds_t2m, "t2m")
            t2m_loaded = True

    if not t2m_loaded:
        log.warning("t2m not found — using constant 25C proxy for temperature")
        df_t2m = df_tp[["time"]].copy()
        df_t2m["t2m"] = 298.15   # 25C in Kelvin as proxy

    df = pd.merge(df_tp, df_t2m, on="time", how="inner")'''

if old_loader in content:
    content = content.replace(old_loader, new_loader)
    print("OK — _load_era5 updated to handle separate tp/t2m files")
else:
    print("SKIP — loader block not found")

# 3. Update build_features to also resolve t2m file and pass it
old_build = '''    pt_file = _find_era5_file(ERA5_TP_PRIMARY, ERA5_TP_FALLBACK)
    er_file = ERA5_DIR / ERA5_ER_PRIMARY   # None-safe: passed to _load_era5

    log.info("PROJECT_ROOT  : %s", PROJECT_ROOT)
    log.info("ERA5 pt file  : %s", pt_file)
    log.info("ERA5 er file  : %s", er_file)
    log.info("Soil dir      : %s", soil_dir)

    era5_df = _load_era5(pt_file, er_file)'''

new_build = '''    pt_file  = _find_era5_file(ERA5_TP_PRIMARY,  ERA5_TP_FALLBACK)
    t2m_file = _find_era5_file(ERA5_T2M_PRIMARY, ERA5_T2M_FALLBACK)
    er_file  = ERA5_DIR / ERA5_ER_PRIMARY   # optional: evap+runoff

    log.info("PROJECT_ROOT  : %s", PROJECT_ROOT)
    log.info("ERA5 tp  file : %s", pt_file)
    log.info("ERA5 t2m file : %s", t2m_file)
    log.info("ERA5 er  file : %s (exists=%s)", er_file.name, er_file.exists())
    log.info("Soil dir      : %s", soil_dir)

    # Pass t2m_file via er_file slot — _load_era5 handles both cases
    # (same file or separate files for tp/t2m)
    era5_df = _load_era5(pt_file, t2m_file if t2m_file != pt_file else er_file)'''

if old_build in content:
    content = content.replace(old_build, new_build)
    print("OK — build_features updated to resolve t2m file")
else:
    print("SKIP — build_features block not found")

FE.write_text(content, encoding="utf-8")

try:
    ast.parse(content)
    print("\nSyntax OK — feature_engineer.py is clean")
except SyntaxError as e:
    lines = content.split("\n")
    print(f"\nSyntaxError line {e.lineno}: {e.msg}")
    print(f"  >>> {lines[e.lineno-1]}")