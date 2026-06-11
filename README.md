# MLOps Batch Signal Pipeline

A minimal MLOps-style batch job that:

1. Loads config from YAML (seed, window, version)
2. Reads a 10,000-row OHLCV CSV
3. Computes a rolling mean on `close`
4. Generates a binary signal (`1` if `close > rolling_mean`, else `0`)
5. Writes structured metrics JSON + detailed log file

---

## Project Structure

```
mlops-task/
├── run.py            # Main pipeline script
├── config.yaml       # Job configuration
├── data.csv          # OHLCV input data (10,000 rows)
├── requirements.txt  # Python dependencies
├── Dockerfile        # Container definition
├── metrics.json      # Sample output (success run)
├── run.log           # Sample log (success run)
└── README.md
```

---

## Prerequisites

- **Local:** Python 3.9+ and pip
- **Docker:** Docker Engine 20+

---

## Local Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

All four arguments are required — no hardcoded paths.

### 3. View outputs

```bash
cat metrics.json   # structured metrics
cat run.log        # detailed execution log
```

---

## Docker Build & Run

### Build

```bash
docker build -t mlops-task .
```

### Run

```bash
docker run --rm mlops-task
```

The container:
- Bundles `data.csv` and `config.yaml` at build time
- Prints the final metrics JSON to **stdout**
- Writes `metrics.json` and `run.log` inside the container
- Exits **0** on success, **non-zero** on failure

### Persist outputs to host (optional)

```bash
docker run --rm -v "$(pwd)/output:/app" mlops-task
```

`metrics.json` and `run.log` will appear in `./output/` on your machine.

---

## Configuration (`config.yaml`)

| Key       | Type    | Description                                  |
|-----------|---------|----------------------------------------------|
| `seed`    | int     | NumPy random seed for reproducibility        |
| `window`  | int     | Rolling mean window size (positive integer)  |
| `version` | string  | Pipeline version tag written to metrics JSON |

```yaml
seed: 42
window: 5
version: "v1"
```

---

## Signal Logic

```
rolling_mean[i] = mean(close[i-window+1 : i+1])   # NaN for first (window-1) rows
signal[i]       = 1  if close[i] > rolling_mean[i]
                  0  otherwise (including warm-up rows where rolling_mean is NaN)
```

> **Design note:** The first `window - 1` rows produce NaN for `rolling_mean`.
> In pandas, `close > NaN` evaluates to `False`, so those rows receive `signal = 0`.
> This is consistent and deterministic — no fill or interpolation is applied.

---

## Output: `metrics.json`

### Success

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4989,
  "latency_ms": 26,
  "seed": 42,
  "status": "success"
}
```

### Error

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found. Available columns: ['date', 'open', 'high', 'low', 'volume']"
}
```

> `metrics.json` is **always** written — in both success and error cases.

---

## Validated Error Cases

| Scenario                        | Behaviour                                   |
|---------------------------------|---------------------------------------------|
| Input file not found            | `error` status + descriptive message        |
| Invalid / non-CSV file          | `error` status + parse error detail         |
| Empty CSV file                  | `error` status                              |
| Missing `close` column          | `error` status + lists available columns    |
| Config file not found           | `error` status                              |
| Config missing required fields  | `error` status + lists missing fields       |
| Invalid field types in config   | `error` status + type mismatch detail       |

---

## Reproducibility

- `numpy.random.seed(seed)` is set from config before any processing
- Rolling mean uses `min_periods=window` (no partial windows)
- Given the same `data.csv` and `config.yaml`, every run produces bit-for-bit identical `metrics.json`

---

## Observability

`run.log` captures:

- Job start timestamp and all CLI arguments
- Config values after validation
- Dataset row count and column list
- Rolling mean details (window, valid rows, warm-up NaN count)
- Signal distribution (bullish vs bearish count)
- Final metrics summary
- Job end status
- Full stack traces on error
