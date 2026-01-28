# Streamlit Data Quality App

This repo contains a small Streamlit app that runs YAML-driven data quality checks over a primary dataset plus optional related datasets.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Try the example

1. Start the app (`streamlit run app.py`)
2. Upload `examples/config.yaml`
3. Click **Run DQ Checks**
4. Download the Excel evidence file

## YAML config (minimal)

- `data_source.path`: main dataset path (relative to repo root or absolute)
- `related_datasets`: mapping of name -> dataset config
- `checks`: list of checks to run

Supported check `type` values:

- `not_null` (column required)
- `unique` (column required)
- `between` (column + `min` + `max`)
- `in_set` (column + `allowed` list)
- `regex` (column + `pattern`)
- `fk` (column + `ref_dataset` + `ref_column`)
- `row_count_min` (`min`)
- `row_count_max` (`max`)

