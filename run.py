"""
MLOps Batch Signal Pipeline
----------------------------
Loads OHLCV data, computes a rolling mean on close price,
generates a binary trading signal, and writes structured metrics.

Usage:
    python run.py --input data.csv --config config.yaml \
                  --output metrics.json --log-file run.log
"""

import argparse
import io
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    """Configure file + stdout logging with a consistent format."""
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # Detailed log → file
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # INFO+ → stdout (visible in Docker logs)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


# ---------------------------------------------------------------------------
# Step 1 – Config
# ---------------------------------------------------------------------------

def load_config(config_path: str, logger: logging.Logger) -> dict:
    """Parse YAML config and validate all required fields."""
    required = {"seed", "window", "version"}

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path) as fh:
        config = yaml.safe_load(fh)

    if not isinstance(config, dict):
        raise ValueError("Config file must be a YAML mapping (key: value pairs).")

    missing = required - config.keys()
    if missing:
        raise ValueError(f"Config is missing required field(s): {sorted(missing)}")

    # Type checks
    if not isinstance(config["seed"], int):
        raise TypeError(f"'seed' must be an integer, got {type(config['seed']).__name__}.")
    if not isinstance(config["window"], int) or config["window"] < 1:
        raise ValueError(f"'window' must be a positive integer, got {config['window']!r}.")
    if not isinstance(config["version"], str) or not config["version"].strip():
        raise ValueError(f"'version' must be a non-empty string, got {config['version']!r}.")

    logger.info(
        "Config loaded and validated — "
        f"seed={config['seed']}, window={config['window']}, version={config['version']!r}"
    )
    return config


# ---------------------------------------------------------------------------
# Step 2 – Dataset
# ---------------------------------------------------------------------------

def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    """Load CSV and validate structure / required columns."""
    path = Path(input_path)

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV ({input_path}): {exc}") from exc

    # Handle Google Sheets export quirk: entire row wrapped in outer double-quotes
    # → file parses as a single column whose header contains commas
    if len(df.columns) == 1 and "," in df.columns[0]:
        logger.debug("Single-quoted row format detected; re-parsing with stripped outer quotes.")
        try:
            raw_lines = open(path, encoding="utf-8").readlines()
            cleaned   = [ln.strip().strip('"') + "\n" for ln in raw_lines if ln.strip()]
            df        = pd.read_csv(io.StringIO("".join(cleaned)))
        except Exception as exc:
            raise ValueError(f"Failed to re-parse wrapped CSV format: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV is empty (no rows).")

    cols_lower = {c.strip().lower(): c for c in df.columns}
    if "close" not in cols_lower:
        raise ValueError(
            f"Required column 'close' not found. "
            f"Available columns: {list(df.columns)}"
        )

    # Normalise column name to lowercase
    if cols_lower["close"] != "close":
        df = df.rename(columns={cols_lower["close"]: "close"})

    if df["close"].isnull().all():
        raise ValueError("Column 'close' contains only null/NaN values.")

    logger.info(
        f"Dataset loaded — {len(df):,} rows, "
        f"columns: {list(df.columns)}, "
        f"close range: [{df['close'].min():.4f}, {df['close'].max():.4f}]"
    )
    return df


# ---------------------------------------------------------------------------
# Step 3 – Rolling mean
# ---------------------------------------------------------------------------

def compute_rolling_mean(
    df: pd.DataFrame, window: int, logger: logging.Logger
) -> pd.DataFrame:
    """
    Compute rolling mean on 'close' with the given window.

    Design decision: min_periods=window, so the first (window-1) rows
    produce NaN. Those rows receive signal=0 in the next step because
    pandas evaluates `close > NaN` as False.  This is documented and
    consistent; no forward-fill or back-fill is applied.
    """
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window, min_periods=window).mean()

    nan_count   = df["rolling_mean"].isna().sum()
    valid_count = len(df) - nan_count
    logger.info(
        f"Rolling mean computed — window={window}, "
        f"valid rows={valid_count:,}, "
        f"NaN rows (warm-up)={nan_count} (first {window - 1} rows excluded)"
    )
    return df


# ---------------------------------------------------------------------------
# Step 4 – Signal
# ---------------------------------------------------------------------------

def compute_signal(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """
    Generate binary signal for every row:
        signal = 1  if close > rolling_mean
        signal = 0  otherwise (including warm-up rows where rolling_mean is NaN)
    """
    df = df.copy()
    # Comparison with NaN safely returns False → signal 0 for warm-up rows
    df["signal"] = (df["close"] > df["rolling_mean"]).astype(int)

    bull = int((df["signal"] == 1).sum())
    bear = int((df["signal"] == 0).sum())
    logger.info(
        f"Signal generated — bullish(1)={bull:,}, bearish/warmup(0)={bear:,}, "
        f"total={len(df):,}"
    )
    return df


# ---------------------------------------------------------------------------
# Step 5 – Metrics output
# ---------------------------------------------------------------------------

def write_metrics(output_path: str, metrics: dict, logger: logging.Logger) -> None:
    """Write metrics dict to a JSON file; create parent directories if needed."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(metrics, fh, indent=2)
    logger.info(f"Metrics written → {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="MLOps Batch Signal Pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV (OHLCV)")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file",
                        help="Path for output log file")
    args = parser.parse_args()

    start_ts  = time.time()
    logger    = setup_logging(args.log_file)
    version   = "unknown"  # filled after config loads

    logger.info("=" * 60)
    logger.info("MLOps pipeline job started")
    logger.info(
        f"Args — input={args.input!r}, config={args.config!r}, "
        f"output={args.output!r}, log={args.log_file!r}"
    )

    try:
        # ── 1. Config ──────────────────────────────────────────────────────
        config  = load_config(args.config, logger)
        version = config["version"]
        seed    = config["seed"]
        window  = config["window"]

        np.random.seed(seed)
        logger.info(f"Random seed set to {seed} (numpy)")

        # ── 2. Dataset ─────────────────────────────────────────────────────
        df = load_dataset(args.input, logger)

        # ── 3. Rolling mean ────────────────────────────────────────────────
        logger.info("Computing rolling mean …")
        df = compute_rolling_mean(df, window, logger)

        # ── 4. Signal ──────────────────────────────────────────────────────
        logger.info("Generating binary signal …")
        df = compute_signal(df, logger)

        # ── 5. Metrics ─────────────────────────────────────────────────────
        rows_processed = len(df)
        signal_rate    = round(float(df["signal"].mean()), 4)
        latency_ms     = round((time.time() - start_ts) * 1000)

        metrics = {
            "version":        version,
            "rows_processed": rows_processed,
            "metric":         "signal_rate",
            "value":          signal_rate,
            "latency_ms":     latency_ms,
            "seed":           seed,
            "status":         "success",
        }

        logger.info(
            f"Metrics — rows_processed={rows_processed:,}, "
            f"signal_rate={signal_rate}, latency_ms={latency_ms}"
        )

        write_metrics(args.output, metrics, logger)
        logger.info("Job finished — status=success")
        logger.info("=" * 60)

        # Print final JSON to stdout (required by Docker spec)
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as exc:
        logger.error(f"Job failed: {exc}", exc_info=True)

        error_metrics = {
            "version":       version,
            "status":        "error",
            "error_message": str(exc),
        }

        try:
            write_metrics(args.output, error_metrics, logger)
        except Exception as write_err:
            logger.error(f"Could not write error metrics: {write_err}")

        logger.info("Job finished — status=error")
        logger.info("=" * 60)

        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
