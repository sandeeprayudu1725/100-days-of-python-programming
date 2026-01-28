"""
YAML-driven Data Quality (DQ) Engine using Polars.

- Loads a main dataset + optional related datasets (for referential integrity checks)
- Runs ONLY the checks configured under `checks:` in the YAML
- Returns: (summary_df, failed_samples)
"""

import os
import csv
import datetime
from typing import Dict, Any, List, Tuple

import polars as pl


def detect_delimiter(path: str, sample_size: int = 5000) -> str:
    """
    Very simple delimiter detector.
    Tries common delimiters: ',', '|', ';', '\\t', '~'
    Uses csv.Sniffer on a small sample.
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        sample = f.read(sample_size)
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=[",", "|", ";", "\t", "~"])
        return dialect.delimiter
    except Exception:
        return ","  # fallback


class DQEngine:
    """
    DQ Engine that supports these check types:

    1) column_name           - Column name check
    2) datatype_length       - Datatype & length check
    3) completeness          - Completeness (null %) check
    4) uniqueness            - Uniqueness / composite key check
    5) referential_integrity - Parent/child FK check
    6) accuracy              - Business rule expression check
    7) date_accuracy         - Date format & range check
    8) positive_integer      - Positive integer check
    9) decimal               - Decimal precision & scale check
    10) range                - Min/max range check
    11) composite_constraint - IF (condition) THEN (assertion) business rules

    Which checks run depends ONLY on what is configured in YAML under `checks:`.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.dataset_name = config.get("dataset_name", "unknown_dataset")
        self.df: pl.DataFrame | None = None
        self.related_dfs: Dict[str, pl.DataFrame] = {}

    # ---------------- DATA LOADING ----------------

    def _infer_format(self, path: str, fmt: str) -> str:
        fmt = (fmt or "auto").lower()
        if fmt != "auto":
            return fmt

        ext = os.path.splitext(path)[1].lower()
        if ext in [".csv", ".txt", ".dat", ".tsv", ".psv"]:
            return "csv"
        if ext in [".xlsx", ".xls"]:
            return "excel"
        if ext in [".parquet"]:
            return "parquet"
        if ext in [".json"]:
            return "json"
        return "csv"  # safe default

    def _load_main_dataset(self) -> None:
        src = self.config["data_source"]
        path = src["path"]
        fmt = self._infer_format(path, src.get("format", "auto"))
        delimiter_cfg = src.get("delimiter", "auto")

        delimiter = None
        if fmt == "csv":
            delimiter = detect_delimiter(path) if delimiter_cfg == "auto" else delimiter_cfg

        if fmt == "csv":
            self.df = pl.read_csv(path, separator=delimiter, infer_schema_length=1000)

        elif fmt == "excel":
            try:
                self.df = pl.read_excel(path)
            except AttributeError:
                import pandas as pd  # type: ignore

                self.df = pl.from_pandas(pd.read_excel(path))

        elif fmt == "parquet":
            self.df = pl.read_parquet(path)

        elif fmt == "json":
            self.df = pl.read_json(path)

        else:
            raise ValueError(f"Unsupported format: {fmt}")

    def _load_related_datasets(self) -> None:
        related = self.config.get("related_datasets", {}) or {}
        for name, src in related.items():
            path = src["path"]
            fmt = self._infer_format(path, src.get("format", "auto"))
            delimiter_cfg = src.get("delimiter", "auto")

            delimiter = None
            if fmt == "csv":
                delimiter = detect_delimiter(path) if delimiter_cfg == "auto" else delimiter_cfg

            if fmt == "csv":
                self.related_dfs[name] = pl.read_csv(
                    path, separator=delimiter, infer_schema_length=1000
                )

            elif fmt == "excel":
                try:
                    self.related_dfs[name] = pl.read_excel(path)
                except AttributeError:
                    import pandas as pd  # type: ignore

                    self.related_dfs[name] = pl.from_pandas(pd.read_excel(path))

            elif fmt == "parquet":
                self.related_dfs[name] = pl.read_parquet(path)

            elif fmt == "json":
                self.related_dfs[name] = pl.read_json(path)

            else:
                raise ValueError(f"Unsupported format for related dataset {name}: {fmt}")

    # ---------------- PUBLIC RUNNER ----------------

    def run_checks(self) -> Tuple[pl.DataFrame, Dict[str, pl.DataFrame]]:
        """
        Runs all checks configured in YAML for this dataset.

        Returns:
          summary_df: Polars DataFrame with one row per check
          failed_samples: {check_name: DataFrame} with sample bad rows
        """
        if self.df is None:
            self._load_main_dataset()

        if not self.related_dfs:
            self._load_related_datasets()

        summaries: List[Dict[str, Any]] = []
        failed_samples: Dict[str, pl.DataFrame] = {}

        for check in self.config.get("checks", []):
            ctype = check["type"]
            name = check["name"]
            label = check.get("label", name)
            desc = check.get("description", "")
            severity = check.get("severity", "info")

            try:
                if ctype == "column_name":
                    result = self._check_column_name(check)
                elif ctype == "datatype_length":
                    result = self._check_datatype_length(check)
                elif ctype == "completeness":
                    result = self._check_completeness(check)
                elif ctype == "uniqueness":
                    result = self._check_uniqueness(check)
                elif ctype == "referential_integrity":
                    result = self._check_referential_integrity(check)
                elif ctype == "accuracy":
                    result = self._check_accuracy(check)
                elif ctype == "date_accuracy":
                    result = self._check_date_accuracy(check)
                elif ctype == "positive_integer":
                    result = self._check_positive_integer(check)
                elif ctype == "decimal":
                    result = self._check_decimal(check)
                elif ctype == "range":
                    result = self._check_range(check)
                elif ctype == "composite_constraint":
                    result = self._check_composite_constraint(check)
                else:
                    result = {
                        "status": "SKIPPED",
                        "message": f"Unsupported check type: {ctype}",
                    }
            except Exception as e:
                result = {"status": "ERROR", "message": f"Exception during check: {e}"}

            failed_sample = result.pop("failed_sample", None)

            summary_record = {
                "check_name": name,
                "label": label,
                "type": ctype,
                "status": result.get("status", "UNKNOWN"),
                "severity": severity,
                "message": result.get("message", ""),
                "details": {
                    k: v for k, v in result.items() if k not in ["status", "message"]
                },
                "description": desc,
            }
            summaries.append(summary_record)

            if failed_sample is not None and isinstance(failed_sample, pl.DataFrame):
                failed_samples[name] = failed_sample

        summary_df = pl.DataFrame(summaries)
        return summary_df, failed_samples

    # ---------------- CHECKS IMPLEMENTATION ----------------

    # 1) Column Name Check
    def _check_column_name(self, check: Dict[str, Any]) -> Dict[str, Any]:
        expected = check.get("expected_columns", [])
        allow_extra = check.get("allow_extra", True)

        actual_cols = set(self.df.columns)
        expected_set = set(expected)

        missing = sorted(list(expected_set - actual_cols))
        extra = sorted(list(actual_cols - expected_set)) if not allow_extra else []

        status = "PASS" if not missing and not extra else "FAIL"
        msg_parts = []
        if missing:
            msg_parts.append(f"Missing: {missing}")
        if extra:
            msg_parts.append(f"Extra: {extra}")
        if not msg_parts:
            msg_parts.append("All expected columns present")

        return {
            "status": status,
            "message": " | ".join(msg_parts),
            "missing_columns": missing,
            "extra_columns": extra,
        }

    # 2) Datatype & Length Check
    def _check_datatype_length(self, check: Dict[str, Any]) -> Dict[str, Any]:
        cols_cfg = check.get("columns", {})
        invalid_rows_list: List[pl.DataFrame] = []
        issues: List[str] = []

        for col, cfg in cols_cfg.items():
            if col not in self.df.columns:
                issues.append(f"{col}: column missing")
                continue

            logical_type = cfg.get("logical_type", "STRING").upper()

            # STRING
            if logical_type == "STRING":
                max_len = cfg.get("max_length", None)
                if max_len is not None:
                    invalid = self.df.filter(
                        pl.col(col).cast(pl.Utf8, strict=False).str.len_chars() > max_len
                    )
                    if invalid.height > 0:
                        issues.append(
                            f"{col}: {invalid.height} rows exceed max_length {max_len}"
                        )
                        invalid_rows_list.append(invalid)

            # DECIMAL / NUMBER / FLOAT
            elif logical_type in ("DECIMAL", "NUMBER", "FLOAT"):
                s_str = self.df[col].cast(pl.Utf8, strict=False)

                mask_invalid = ~s_str.str.strip_chars().str.match(r"^-?\d+(\.\d+)?$")
                invalid_numeric = self.df.filter(mask_invalid)
                if invalid_numeric.height > 0:
                    issues.append(f"{col}: {invalid_numeric.height} rows are not valid numbers")
                    invalid_rows_list.append(invalid_numeric)

                precision = cfg.get("precision", None)
                scale = cfg.get("scale", None)

                if scale is not None:
                    with_dot_mask = s_str.str.contains(r"\.")
                    with_dot_df = self.df.filter(with_dot_mask)
                    with_dot_str = s_str.filter(with_dot_mask)

                    frac_len = with_dot_str.str.split(".").list.get(1).str.len_chars()
                    invalid_scale_mask = frac_len > scale
                    invalid_scale = with_dot_df.filter(invalid_scale_mask)
                    if invalid_scale.height > 0:
                        issues.append(f"{col}: {invalid_scale.height} rows exceed scale {scale}")
                        invalid_rows_list.append(invalid_scale)

                if precision is not None:
                    digits_only = s_str.str.replace_all(r"\.", "").str.replace_all(r"-", "")
                    invalid_precision_mask = digits_only.str.len_chars() > precision
                    invalid_precision = self.df.filter(invalid_precision_mask)
                    if invalid_precision.height > 0:
                        issues.append(
                            f"{col}: {invalid_precision.height} rows exceed precision {precision}"
                        )
                        invalid_rows_list.append(invalid_precision)

            # DATE
            elif logical_type == "DATE":
                fmt = cfg.get("format", "%Y-%m-%d")
                df2 = self.df.with_columns(
                    pl.when(pl.col(col).is_null())
                    .then(None)
                    .otherwise(
                        pl.col(col)
                        .cast(pl.Utf8, strict=False)
                        .str.strptime(pl.Date, fmt, strict=False)
                    )
                    .alias("__parsed_date__")
                )
                invalid = df2.filter(
                    pl.col("__parsed_date__").is_null() & pl.col(col).is_not_null()
                ).drop("__parsed_date__")
                if invalid.height > 0:
                    issues.append(f"{col}: {invalid.height} rows have invalid date format ({fmt})")
                    invalid_rows_list.append(invalid)

            else:
                issues.append(f"{col}: unsupported logical_type {logical_type}")

        if issues:
            all_invalid = pl.concat(invalid_rows_list).unique() if invalid_rows_list else None
            out: Dict[str, Any] = {"status": "FAIL", "message": " | ".join(issues)}
            if all_invalid is not None:
                out["failed_sample"] = all_invalid.head(50)
            return out

        return {"status": "PASS", "message": "All columns satisfy configured datatype and length rules"}

    # 3) Completeness Check
    def _check_completeness(self, check: Dict[str, Any]) -> Dict[str, Any]:
        cols_cfg = check.get("columns", {})
        total = self.df.height
        issues: List[str] = []
        invalid_rows_list: List[pl.DataFrame] = []

        for col, cfg in cols_cfg.items():
            if col not in self.df.columns:
                issues.append(f"{col}: column missing")
                continue

            max_null_pct = float(cfg.get("max_null_pct", 0.0))
            null_count = self.df[col].null_count()
            null_pct = (null_count / total * 100) if total else 0.0

            if null_pct > max_null_pct:
                issues.append(f"{col}: null_pct={null_pct:.2f} > allowed {max_null_pct:.2f}")
                invalid_rows_list.append(self.df.filter(pl.col(col).is_null()))

        if issues:
            all_invalid = (
                pl.concat(invalid_rows_list).unique() if invalid_rows_list else self.df.head(0)
            )
            return {
                "status": "FAIL",
                "message": " | ".join(issues),
                "failed_sample": all_invalid.head(50),
            }

        return {"status": "PASS", "message": "Completeness within allowed thresholds"}

    # 4) Uniqueness Check
    def _check_uniqueness(self, check: Dict[str, Any]) -> Dict[str, Any]:
        cols = check.get("columns", [])
        if not cols:
            return {"status": "SKIPPED", "message": "No columns provided for uniqueness check"}

        grp = self.df.group_by(cols).agg(pl.len().alias("cnt"))
        dup = grp.filter(pl.col("cnt") > 1)

        if dup.height == 0:
            return {"status": "PASS", "message": "No duplicate keys found"}

        dup_keys = dup.select(cols)
        dup_rows = self.df.join(dup_keys, on=cols, how="inner")

        return {
            "status": "FAIL",
            "message": f"Found {dup_rows.height} duplicate rows for key {cols}",
            "failed_sample": dup_rows.head(50),
        }

    # 5) Referential Integrity Check
    def _check_referential_integrity(self, check: Dict[str, Any]) -> Dict[str, Any]:
        child_cfg = check["child"]
        parent_cfg = check["parent"]

        child_df = self.df if child_cfg["data_source"] == "self" else self.related_dfs[child_cfg["data_source"]]
        parent_df = self.df if parent_cfg["data_source"] == "self" else self.related_dfs[parent_cfg["data_source"]]

        child_cols = child_cfg["columns"]
        parent_cols = parent_cfg["columns"]

        parent_keys = parent_df.select(parent_cols).unique()

        missing = child_df.join(
            parent_keys,
            left_on=child_cols,
            right_on=parent_cols,
            how="anti",
        )

        if missing.height == 0:
            return {"status": "PASS", "message": "All foreign keys present in parent dataset"}

        return {
            "status": "FAIL",
            "message": f"{missing.height} child rows missing in parent dataset",
            "failed_sample": missing.head(50),
        }

    # helper for expression-based checks
    def _safe_bool_expr(self, df: pl.DataFrame, expr: str) -> pl.Series:
        """
        Lightweight expression evaluator.
        Example expr:
          "(STATUS == 'CLOSED') & (BALANCE == 0)"
        Columns are accessed as df[col_name].
        Returns a boolean Series mask.
        """
        local_env = {col: df[col] for col in df.columns}
        return eval(expr, {"__builtins__": {}}, local_env)

    # 6) Accuracy Check
    def _check_accuracy(self, check: Dict[str, Any]) -> Dict[str, Any]:
        expr = check.get("expression")
        if not expr:
            return {"status": "SKIPPED", "message": "No expression provided"}

        cond = self._safe_bool_expr(self.df, expr)
        invalid = self.df.filter(~cond)

        if invalid.height == 0:
            return {"status": "PASS", "message": "Accuracy rule satisfied for all rows"}

        return {
            "status": "FAIL",
            "message": f"{invalid.height} rows violate accuracy rule",
            "failed_sample": invalid.head(50),
        }

    # 7) Date Accuracy Check
    def _check_date_accuracy(self, check: Dict[str, Any]) -> Dict[str, Any]:
        col = check["column"]
        fmt = check.get("format", "%Y-%m-%d")
        not_in_future = bool(check.get("not_in_future", False))
        min_date_str = check.get("min_date", None)

        if col not in self.df.columns:
            return {"status": "FAIL", "message": f"Column {col} not found"}

        df2 = self.df.with_columns(
            pl.when(pl.col(col).is_null())
            .then(None)
            .otherwise(pl.col(col).cast(pl.Utf8, strict=False).str.strptime(pl.Date, fmt, strict=False))
            .alias("__parsed_date__")
        )

        issues: List[str] = []
        invalid_rows_list: List[pl.DataFrame] = []

        invalid_format = df2.filter(
            pl.col("__parsed_date__").is_null() & pl.col(col).is_not_null()
        ).drop("__parsed_date__")
        if invalid_format.height > 0:
            issues.append(f"{invalid_format.height} rows have invalid date format")
            invalid_rows_list.append(invalid_format)

        today = datetime.date.today()

        if not_in_future:
            fut = df2.filter(pl.col("__parsed_date__") > today).drop("__parsed_date__")
            if fut.height > 0:
                issues.append(f"{fut.height} rows have future dates")
                invalid_rows_list.append(fut)

        if min_date_str:
            min_date = datetime.datetime.strptime(min_date_str, "%Y-%m-%d").date()
            too_old = df2.filter(pl.col("__parsed_date__") < min_date).drop("__parsed_date__")
            if too_old.height > 0:
                issues.append(f"{too_old.height} rows are before {min_date_str}")
                invalid_rows_list.append(too_old)

        if issues:
            all_invalid = pl.concat(invalid_rows_list).unique() if invalid_rows_list else self.df.head(0)
            return {
                "status": "FAIL",
                "message": " | ".join(issues),
                "failed_sample": all_invalid.head(50),
            }

        return {"status": "PASS", "message": "Date accuracy rules satisfied"}

    # 8) Positive Integer Check
    def _check_positive_integer(self, check: Dict[str, Any]) -> Dict[str, Any]:
        col = check["column"]
        allow_zero = bool(check.get("allow_zero", False))

        if col not in self.df.columns:
            return {"status": "FAIL", "message": f"Column {col} not found"}

        series = self.df[col].cast(pl.Int64, strict=False)
        mask_invalid = series.is_null() | (series < 0) | ((not allow_zero) & (series == 0))
        invalid = self.df.filter(mask_invalid)

        if invalid.height == 0:
            return {"status": "PASS", "message": "All values are valid positive integers"}

        return {
            "status": "FAIL",
            "message": f"{invalid.height} rows violate positive integer rule",
            "failed_sample": invalid.head(50),
        }

    # 9) Decimal Check
    def _check_decimal(self, check: Dict[str, Any]) -> Dict[str, Any]:
        col = check["column"]
        precision = check.get("precision", None)
        scale = check.get("scale", None)

        if col not in self.df.columns:
            return {"status": "FAIL", "message": f"Column {col} not found"}

        s_str = self.df[col].cast(pl.Utf8, strict=False)
        invalid_rows_list: List[pl.DataFrame] = []
        issues: List[str] = []

        mask_invalid_num = ~s_str.str.strip_chars().str.match(r"^-?\d+(\.\d+)?$")
        invalid_numeric = self.df.filter(mask_invalid_num)
        if invalid_numeric.height > 0:
            issues.append(f"{invalid_numeric.height} rows are not valid decimal numbers")
            invalid_rows_list.append(invalid_numeric)

        if scale is not None:
            with_dot_mask = s_str.str.contains(r"\.")
            with_dot_df = self.df.filter(with_dot_mask)
            with_dot_str = s_str.filter(with_dot_mask)

            frac_len = with_dot_str.str.split(".").list.get(1).str.len_chars()
            invalid_scale_mask = frac_len > scale
            invalid_scale = with_dot_df.filter(invalid_scale_mask)

            if invalid_scale.height > 0:
                issues.append(f"{invalid_scale.height} rows exceed scale {scale}")
                invalid_rows_list.append(invalid_scale)

        if precision is not None:
            digits_only = s_str.str.replace_all(r"\.", "").str.replace_all(r"-", "")
            invalid_precision_mask = digits_only.str.len_chars() > precision
            invalid_precision = self.df.filter(invalid_precision_mask)

            if invalid_precision.height > 0:
                issues.append(f"{invalid_precision.height} rows exceed precision {precision}")
                invalid_rows_list.append(invalid_precision)

        if issues:
            all_invalid = pl.concat(invalid_rows_list).unique() if invalid_rows_list else self.df.head(0)
            return {
                "status": "FAIL",
                "message": " | ".join(issues),
                "failed_sample": all_invalid.head(50),
            }

        return {"status": "PASS", "message": "All values satisfy decimal precision/scale"}

    # 10) Range Check
    def _check_range(self, check: Dict[str, Any]) -> Dict[str, Any]:
        col = check["column"]
        min_val = check.get("min", None)
        max_val = check.get("max", None)

        if col not in self.df.columns:
            return {"status": "FAIL", "message": f"Column {col} not found"}

        cond = pl.lit(True)
        if min_val is not None:
            cond &= pl.col(col) >= min_val
        if max_val is not None:
            cond &= pl.col(col) <= max_val

        invalid = self.df.filter(~cond & pl.col(col).is_not_null())

        if invalid.height == 0:
            return {"status": "PASS", "message": "All values are within configured range"}

        return {
            "status": "FAIL",
            "message": f"{invalid.height} rows out of range",
            "failed_sample": invalid.head(50),
        }

    # 11) Composite Constraint Check
    def _check_composite_constraint(self, check: Dict[str, Any]) -> Dict[str, Any]:
        cond_expr = check.get("condition_expression")
        assert_expr = check.get("assertion_expression")

        if not cond_expr or not assert_expr:
            return {"status": "SKIPPED", "message": "Condition or assertion missing"}

        cond = self._safe_bool_expr(self.df, cond_expr)
        relevant_rows = self.df.filter(cond)
        assertion_mask = self._safe_bool_expr(relevant_rows, assert_expr)
        invalid = relevant_rows.filter(~assertion_mask)

        if invalid.height == 0:
            return {"status": "PASS", "message": "Composite constraint satisfied"}

        return {
            "status": "FAIL",
            "message": f"{invalid.height} rows violate composite constraint",
            "failed_sample": invalid.head(50),
        }

