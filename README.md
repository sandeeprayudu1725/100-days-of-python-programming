# TD Data Quality Checks (Streamlit)

This repo contains a small Streamlit UI (`streamlit_app.py`) and a YAML-driven DQ engine (`dq_engine.py`) to run configurable data-quality checks over a main dataset and optional related datasets.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## YAML config (example)

```yaml
dataset_name: demo

data_source:
  path: /absolute/path/to/main.csv
  format: auto        # auto|csv|excel|parquet|json
  delimiter: auto     # auto or a character like "," or "|"

related_datasets:
  customers:
    path: /absolute/path/to/customers.csv
    format: auto
    delimiter: auto

checks:
  - name: colnames
    type: column_name
    expected_columns: ["id", "customer_id", "amount"]
    allow_extra: true

  - name: completeness_amount
    type: completeness
    columns:
      amount:
        max_null_pct: 0

  - name: fk_customer
    type: referential_integrity
    child:
      data_source: self
      columns: ["customer_id"]
    parent:
      data_source: customers
      columns: ["id"]
```

