"""
DroughtPredictionModel/predict.py
===================================
CLI script for 6-month-ahead drought forecasting using the trained LSTM.

Usage
-----
  # Forecast using the most recent SEQ_LEN months of real data (default):
  python predict.py

  # Forecast from a custom CSV file:
  python predict.py --input my_features.csv

  # Show full MC Dropout distribution:
  python predict.py --passes 200

  # Save forecast to JSON:
  python predict.py --output forecast.json

CSV format (--input)
---------------------
Must contain SEQ_LEN (default 6) rows, one per month, with these columns:
  rainfall_avg, AET, drainage, H, soil_moisture,
  SMA_1, SMA_3, SMA_6, GWA, month_sin, month_cos

  Example row:
  85.2, 42.1, 12.8, 13.5, 290.4, -2.1, -8.3, -15.2, -6.1, 0.866, 0.5
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
from dateutil.relativedelta import relativedelta

import numpy as np
import pandas as pd
import torch

# ── Make datafetch importable ──
sys.path.insert(0, str(Path(__file__).resolve().parent))
from datafetch.feature_engineer import build_features

# ── Lazy import of train-time constants ──
# We import only what we need so predict.py works without re-running training
FEATURE_COLS = [
    "rainfall_avg", "AET", "drainage", "H",
    "soil_moisture", "SMA_1", "SMA_3", "SMA_6",
    "GWA", "month_sin", "month_cos",
    "NDVI", "NDVI_anomaly",
    "water_demand", "water_stress",
]
SEQ_LEN          = 6
FORECAST_HORIZON = 6
CHECKPOINT_PATH  = Path(__file__).resolve().parent / "checkpoints" / "lstm_best.pt"
DEVICE           = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────
# Model definition (must match train.py)
# ─────────────────────────────────────────────
import torch.nn as nn

class DroughtLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size,
            num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.shared = nn.Sequential(
            nn.Linear(hidden_size, 64), nn.ReLU(), nn.Dropout(p=dropout)
        )
        self.regression_head     = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.classification_head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 3))

    def enable_mc_dropout(self):
        self.eval()
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()

    def forward(self, x):
        out, _     = self.lstm(x)
        shared     = self.shared(out[:, -1, :])
        dsi        = self.regression_head(shared).squeeze(-1)
        cls_logits = self.classification_head(shared)
        return dsi, cls_logits


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def _load_checkpoint():
    """Load model and scaler from checkpoint."""
    if not CHECKPOINT_PATH.exists():
        print(f"ERROR: No checkpoint found at {CHECKPOINT_PATH}")
        print("Run train.py first to train and save the model.")
        sys.exit(1)

    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)

    # Infer hidden size from checkpoint weights
    hidden_size = ckpt["model_state"]["lstm.weight_hh_l0"].shape[1]
    num_layers  = sum(1 for k in ckpt["model_state"] if k.startswith("lstm.weight_hh_l"))

    model = DroughtLSTM(
        input_size  = len(FEATURE_COLS),
        hidden_size = hidden_size,
        num_layers  = num_layers,
        num_classes = 3,
        dropout     = 0.4,
    ).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])

    scaler   = ckpt["scaler"]
    epoch    = ckpt["epoch"]
    best_loss = ckpt["best_loss"]
    print(f"  Loaded checkpoint  epoch={epoch}  best_loss={best_loss:.4f}  "
          f"hidden={hidden_size}  layers={num_layers}")
    return model, scaler


def _dsi_to_class(dsi: float) -> tuple:
    """Convert DSI score to class index and label."""
    if dsi < -7:   return 2, "Severe drought"
    if dsi < -3:   return 1, "Moderate drought"
    if dsi < 3:    return 0, "Stable"
    if dsi < 7:    return 0, "Healthy"
    return 0, "Excess water"


def _forecast_month(reference_month: str = None) -> str:
    """Return the name of the month being forecast."""
    try:
        if reference_month:
            base = datetime.strptime(reference_month, "%Y-%m")
        else:
            base = datetime.now()
        target = base + relativedelta(months=FORECAST_HORIZON)
        return target.strftime("%B %Y")
    except Exception:
        return f"{FORECAST_HORIZON} months ahead"


def _mc_predict(model, x_tensor: torch.Tensor, n_passes: int) -> dict:
    """Run MC Dropout inference and return statistics."""
    model.enable_mc_dropout()
    dsi_samples, cls_samples = [], []

    with torch.no_grad():
        for _ in range(n_passes):
            dsi, logits = model(x_tensor)
            dsi_samples.append(dsi.cpu().item())
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
            cls_samples.append(probs)

    dsi_arr  = np.array(dsi_samples)
    cls_arr  = np.array(cls_samples)   # (n_passes, 3)

    mean_dsi = float(dsi_arr.mean())
    ci_low   = float(np.percentile(dsi_arr, 2.5))
    ci_high  = float(np.percentile(dsi_arr, 97.5))
    std_dsi  = float(dsi_arr.std())

    # Most likely class from mean probabilities
    mean_probs   = cls_arr.mean(axis=0)
    pred_class   = int(mean_probs.argmax())
    class_labels = ["None", "Moderate", "Severe"]

    _, severity = _dsi_to_class(mean_dsi)

    return {
        "DSI_mean":       round(mean_dsi, 3),
        "DSI_std":        round(std_dsi,  3),
        "DSI_CI_low":     round(ci_low,   3),
        "DSI_CI_high":    round(ci_high,  3),
        "drought_class":  pred_class,
        "class_label":    class_labels[pred_class],
        "severity":       severity,
        "class_probs": {
            "None":     round(float(mean_probs[0]), 3),
            "Moderate": round(float(mean_probs[1]), 3),
            "Severe":   round(float(mean_probs[2]), 3),
        },
        "n_passes":       n_passes,
    }


# ─────────────────────────────────────────────
# Input sources
# ─────────────────────────────────────────────
def _load_from_csv(path: Path) -> tuple:
    """Load feature sequence from a CSV file."""
    df = pd.read_csv(path)
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        print(f"ERROR: CSV is missing columns: {missing}")
        print(f"Required columns: {FEATURE_COLS}")
        sys.exit(1)
    if len(df) < SEQ_LEN:
        print(f"ERROR: CSV has {len(df)} rows but SEQ_LEN={SEQ_LEN} rows required.")
        sys.exit(1)
    # Use last SEQ_LEN rows
    seq = df[FEATURE_COLS].values[-SEQ_LEN:]
    ref_month = None
    if "time" in df.columns:
        ref_month = str(df["time"].iloc[-1])[:7]
    return seq, ref_month


def _load_from_real_data() -> tuple:
    """Load the last SEQ_LEN months from the real ERA5+soil moisture pipeline."""
    print("  Loading real data via feature_engineer...")
    df = build_features()
    if "time" in df.columns:
        ref_month = str(df["time"].iloc[-1])
        df = df.drop(columns=["time"])
    else:
        ref_month = None
    seq = df[FEATURE_COLS].values[-SEQ_LEN:]
    return seq, ref_month


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="6-month drought forecast using trained LSTM"
    )
    parser.add_argument(
        "--input", type=str, default=None,
        help="Path to CSV with SEQ_LEN rows of feature data. "
             "If omitted, uses the latest real ERA5+soil moisture data."
    )
    parser.add_argument(
        "--passes", type=int, default=100,
        help="Number of MC Dropout forward passes (default: 100). "
             "Higher = tighter confidence interval but slower."
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Optional path to save forecast as JSON (e.g. forecast.json)"
    )
    args = parser.parse_args()

    print("\n" + "="*60)
    print("  DROUGHT FORECAST SYSTEM — 6-month ahead prediction")
    print("="*60)
    print(f"  Device     : {DEVICE}")
    print(f"  Checkpoint : {CHECKPOINT_PATH}")
    print(f"  MC passes  : {args.passes}")

    # ── Load model ──
    print("\n[1/3] Loading model checkpoint...")
    model, scaler = _load_checkpoint()

    # ── Load input sequence ──
    print("\n[2/3] Preparing input sequence...")
    if args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"ERROR: Input file not found: {input_path}")
            sys.exit(1)
        seq, ref_month = _load_from_csv(input_path)
        print(f"  Source     : {input_path.name}")
    else:
        seq, ref_month = _load_from_real_data()
        print(f"  Source     : real ERA5 + soil moisture data")

    print(f"  Sequence   : {SEQ_LEN} months of features")
    print(f"  Shape      : {seq.shape}")

    # Scale and tensorize
    seq_scaled = scaler.transform(seq)
    x_tensor   = torch.tensor(seq_scaled, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    # ── Run forecast ──
    print(f"\n[3/3] Running {args.passes}-pass MC Dropout forecast...")
    result = _mc_predict(model, x_tensor, n_passes=args.passes)

    # Determine target month label
    target_month = _forecast_month(ref_month)

    # ── Print results ──
    print("\n" + "="*60)
    print(f"  FORECAST TARGET : {target_month}")
    print("="*60)

    dsi    = result["DSI_mean"]
    ci_lo  = result["DSI_CI_low"]
    ci_hi  = result["DSI_CI_high"]
    std    = result["DSI_std"]
    sev    = result["severity"]
    label  = result["class_label"]
    probs  = result["class_probs"]

    # Colour-code severity
    severity_icon = {
        "Severe drought":   "🔴",
        "Moderate drought": "🟡",
        "Stable":           "🟢",
        "Healthy":          "🟢",
        "Excess water":     "🔵",
    }.get(sev, "⚪")

    print(f"\n  {severity_icon}  Condition   : {sev}")
    print(f"  Drought class: {label}")
    print(f"\n  DSI Score    : {dsi:+.3f}  (scale: -10=severe drought, +10=excess water)")
    print(f"  Std dev      : ±{std:.3f}")
    print(f"  95% CI       : [{ci_lo:+.3f},  {ci_hi:+.3f}]")
    ci_width = ci_hi - ci_lo
    confidence = "High" if ci_width < 4 else "Medium" if ci_width < 7 else "Low"
    print(f"  CI width     : {ci_width:.2f}  → Forecast confidence: {confidence}")

    print(f"\n  Class probabilities:")
    for cls, prob in probs.items():
        bar = "█" * int(prob * 20)
        print(f"    {cls:<10} {prob:.1%}  {bar}")

    print("\n" + "="*60)

    # ── Save to JSON ──
    full_result = {
        "forecast_target_month": target_month,
        "input_months":          SEQ_LEN,
        "forecast_horizon":      FORECAST_HORIZON,
        "timestamp":             datetime.now().isoformat(),
        **result
    }

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(json.dumps(full_result, indent=2))
        print(f"  Forecast saved to: {out_path}")

    return full_result


if __name__ == "__main__":
    main()