from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import polars as pl


def _is_csv_like(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in [".csv", ".txt", ".dat", ".tsv", ".psv"]


def detect_encoding(path: str, sample_size: int = 200_000) -> str:
    candidates = ["utf-8", "utf-8-sig", "cp1252", "latin-1"]
    try:
        with open(path, "rb") as f:
            raw = f.read(sample_size)
    except Exception:
        return "unknown"

    for enc in candidates:
        try:
            raw.decode(enc)
            return enc
        except Exception:
            continue
    return "unknown"


def detect_delimiter(path: str, sample_size: int = 50_000) -> str:
    """
    Heuristic delimiter detection for CSV-like files.
    Prefers a delimiter that yields a stable column count across many rows.
    """
    candidates = [",", "\t", "|", ";", ":", "^", "~"]
    try:
        with open(path, "rb") as f:
            raw = f.read(sample_size)
        # Try common encodings for sniffing content
        text = None
        for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except Exception:
                continue
        if text is None:
            return ","
    except Exception:
        return ","

    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return ","

    def score(delim: str) -> Tuple[int, int]:
        # (stability, width) where stability is number of rows matching mode width
        widths: List[int] = []
        for ln in lines[:200]:
            widths.append(len(ln.split(delim)))
        if not widths:
            return (0, 0)
        # mode width
        freq: Dict[int, int] = {}
        for w in widths:
            freq[w] = freq.get(w, 0) + 1
        mode_w = max(freq.items(), key=lambda kv: kv[1])[0]
        stability = freq.get(mode_w, 0)
        return (stability, mode_w)

    best = (0, 0)
    best_delim = ","
    for d in candidates:
        sc = score(d)
        # Prefer stability first, then wider tables
        if sc[0] > best[0] or (sc[0] == best[0] and sc[1] > best[1]):
            best = sc
            best_delim = d
    return best_delim


def _resolve_path(path: str) -> str:
    if not path:
        return path
    # Treat as relative to current working directory (repo root when running streamlit)
    return os.path.abspath(os.path.expanduser(path))


def _read_table(
    path: str,
    *,
    delimiter: str = ",",
    encoding: str = "utf-8",
) -> pl.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    ext = os.path.splitext(path)[1].lower()

    if _is_csv_like(path):
        # Polars supports encodings like "utf8", "utf8-lossy", etc; we pass through.
        # If encoding is unknown, we try a fallback set.
        encs = [encoding] if encoding and encoding != "unknown" else []
        for e in ["utf-8", "utf-8-sig", "cp1252", "latin-1"]:
            if e not in encs:
                encs.append(e)

        last_err: Optional[Exception] = None
        for enc in encs:
            try:
                return pl.read_csv(
                    path,
                    separator=delimiter,
                    encoding=enc,
                    ignore_errors=True,
                    infer_schema_length=10_000,
                )
            except Exception as e:
                last_err = e
        raise RuntimeError(f"Failed reading CSV '{path}': {last_err}")

    if ext in [".parquet"]:
        return pl.read_parquet(path)

    if ext in [".json", ".jsonl", ".ndjson"]:
        # JSONL / NDJSON
        if ext in [".jsonl", ".ndjson"]:
            return pl.read_ndjson(path)
        return pl.read_json(path)

    if ext in [".xlsx", ".xls"]:
        # Prefer polars Excel reader when available; else fallback to pandas via pyarrow.
        try:
            return pl.read_excel(path)
        except Exception as e:
            raise RuntimeError(
                f"Failed reading Excel '{path}'. Install 'fastexcel' if needed. Error: {e}"
            )

    raise ValueError(f"Unsupported file type '{ext}' for path: {path}")


@dataclass(frozen=True)
class CheckResult:
    name: str
    check_type: str
    passed: bool
    failed_count: int
    total_rows: int
    details: str = ""


class DQEngine:
    """
    YAML-driven data quality engine.

    Minimal supported config shape:
      dataset_name: optional
      data_source:
        path: <file>
        delimiter: auto|","|...
        encoding: auto|utf-8|...
      related_datasets:
        <name>:
          path: <file>
          delimiter: auto|...
          encoding: auto|...
      checks:
        - name: <unique check name>
          type: one of:
            not_null, unique, between, in_set, regex, fk, row_count_min, row_count_max
          ... other keys depending on type
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config or {}
        self.dataset_name = (
            str(self.config.get("dataset_name"))
            if self.config.get("dataset_name")
            else self._infer_dataset_name()
        )
        self.df: Optional[pl.DataFrame] = None
        self.related_dfs: Dict[str, pl.DataFrame] = {}

    def _infer_dataset_name(self) -> str:
        data_src = self.config.get("data_source", {}) or {}
        p = str(data_src.get("path", "") or "")
        if p:
            return os.path.splitext(os.path.basename(p))[0] or "dataset"
        return "dataset"

    def _load_main_dataset(self) -> None:
        data_src = self.config.get("data_source", {}) or {}
        path = _resolve_path(str(data_src.get("path", "")))
        if not path:
            raise ValueError("config.data_source.path is required")

        delim_cfg = str(data_src.get("delimiter", "auto")).lower()
        delimiter = detect_delimiter(path) if _is_csv_like(path) and delim_cfg == "auto" else str(
            data_src.get("delimiter", ",")
        )

        enc_cfg = str(data_src.get("encoding", "auto")).lower()
        encoding = detect_encoding(path) if enc_cfg == "auto" else str(data_src.get("encoding"))

        self.df = _read_table(path, delimiter=delimiter, encoding=encoding)

    def _load_related_datasets(self) -> None:
        related_cfg = self.config.get("related_datasets", {}) or {}
        if not isinstance(related_cfg, dict):
            raise ValueError("config.related_datasets must be a mapping")

        for name, cfg in related_cfg.items():
            src = cfg or {}
            path = _resolve_path(str(src.get("path", "")))
            if not path:
                continue

            delim_cfg = str(src.get("delimiter", "auto")).lower()
            delimiter = detect_delimiter(path) if _is_csv_like(path) and delim_cfg == "auto" else str(
                src.get("delimiter", ",")
            )

            enc_cfg = str(src.get("encoding", "auto")).lower()
            encoding = detect_encoding(path) if enc_cfg == "auto" else str(src.get("encoding"))

            self.related_dfs[str(name)] = _read_table(path, delimiter=delimiter, encoding=encoding)

    def run_checks(self, sample_limit: int = 200) -> Tuple[pl.DataFrame, Dict[str, Optional[pl.DataFrame]]]:
        if self.df is None:
            self._load_main_dataset()

        assert self.df is not None

        checks = self.config.get("checks", []) or []
        if not isinstance(checks, list):
            raise ValueError("config.checks must be a list")

        results: List[CheckResult] = []
        failed_samples: Dict[str, Optional[pl.DataFrame]] = {}

        for chk in checks:
            if not isinstance(chk, dict):
                continue
            name = str(chk.get("name") or chk.get("id") or chk.get("type") or "check")
            ctype = str(chk.get("type") or "").strip().lower()

            try:
                res, sample = self._run_single_check(chk, sample_limit=sample_limit)
            except Exception as e:
                total = self.df.height
                res = CheckResult(
                    name=name,
                    check_type=ctype or "unknown",
                    passed=False,
                    failed_count=total,
                    total_rows=total,
                    details=f"ERROR: {e}",
                )
                sample = None

            results.append(res)
            failed_samples[res.name] = sample

        summary = pl.DataFrame(
            [
                {
                    "check_name": r.name,
                    "check_type": r.check_type,
                    "status": "PASS" if r.passed else "FAIL",
                    "failed_count": r.failed_count,
                    "total_rows": r.total_rows,
                    "failed_pct": (r.failed_count / r.total_rows * 100.0) if r.total_rows else 0.0,
                    "details": r.details,
                }
                for r in results
            ]
        )
        return summary, failed_samples

    def _run_single_check(
        self, chk: Dict[str, Any], *, sample_limit: int
    ) -> Tuple[CheckResult, Optional[pl.DataFrame]]:
        assert self.df is not None

        name = str(chk.get("name") or chk.get("id") or chk.get("type") or "check")
        ctype = str(chk.get("type") or "").strip().lower()
        total = self.df.height

        # Dataset-level checks
        if ctype == "row_count_min":
            min_rows = int(chk.get("min", 0))
            passed = total >= min_rows
            failed = 0 if passed else max(0, min_rows - total)
            return (
                CheckResult(
                    name=name,
                    check_type=ctype,
                    passed=passed,
                    failed_count=failed,
                    total_rows=total,
                    details=f"Expected >= {min_rows} rows",
                ),
                None,
            )
        if ctype == "row_count_max":
            max_rows = int(chk.get("max", 0))
            passed = total <= max_rows
            failed = 0 if passed else max(0, total - max_rows)
            return (
                CheckResult(
                    name=name,
                    check_type=ctype,
                    passed=passed,
                    failed_count=failed,
                    total_rows=total,
                    details=f"Expected <= {max_rows} rows",
                ),
                None,
            )

        # Column-level checks
        col = str(chk.get("column", "") or "")
        if not col:
            raise ValueError(f"Check '{name}' missing 'column'")
        if col not in self.df.columns:
            raise ValueError(f"Column '{col}' not found")

        allow_null = bool(chk.get("allow_null", False))

        if ctype == "not_null":
            fail_expr = pl.col(col).is_null()
            failed_df = self.df.filter(fail_expr)
            failed = failed_df.height
            return (
                CheckResult(
                    name=name,
                    check_type=ctype,
                    passed=failed == 0,
                    failed_count=failed,
                    total_rows=total,
                    details=f"'{col}' must be non-null",
                ),
                failed_df.head(sample_limit) if failed else self.df.head(0),
            )

        if ctype == "unique":
            s = self.df.get_column(col)
            # Treat nulls: if allow_null then ignore nulls for uniqueness, else null duplicates count as failures.
            if allow_null:
                non_null = self.df.filter(pl.col(col).is_not_null())
                dup_keys = (
                    non_null.group_by(col).len().filter(pl.col("len") > 1).select(col)
                )
                failed_df = non_null.join(dup_keys, on=col, how="inner")
            else:
                dup_keys = (
                    self.df.group_by(col).len().filter(pl.col("len") > 1).select(col)
                )
                failed_df = self.df.join(dup_keys, on=col, how="inner")
            failed = failed_df.height
            return (
                CheckResult(
                    name=name,
                    check_type=ctype,
                    passed=failed == 0,
                    failed_count=failed,
                    total_rows=total,
                    details=f"'{col}' must be unique",
                ),
                failed_df.head(sample_limit) if failed else self.df.head(0),
            )

        if ctype == "between":
            min_v = chk.get("min")
            max_v = chk.get("max")
            if min_v is None or max_v is None:
                raise ValueError("between check requires 'min' and 'max'")
            # Cast numerics when possible; if cast fails, comparison will error
            expr = pl.col(col)
            if allow_null:
                fail_expr = pl.col(col).is_not_null() & ((expr < float(min_v)) | (expr > float(max_v)))
            else:
                fail_expr = pl.col(col).is_null() | (expr < float(min_v)) | (expr > float(max_v))
            failed_df = self.df.filter(fail_expr)
            failed = failed_df.height
            return (
                CheckResult(
                    name=name,
                    check_type=ctype,
                    passed=failed == 0,
                    failed_count=failed,
                    total_rows=total,
                    details=f"'{col}' must be between {min_v} and {max_v}",
                ),
                failed_df.head(sample_limit) if failed else self.df.head(0),
            )

        if ctype == "in_set":
            allowed = chk.get("allowed", [])
            if not isinstance(allowed, list):
                raise ValueError("in_set check requires 'allowed' list")
            allowed_set = set(allowed)
            if allow_null:
                fail_expr = pl.col(col).is_not_null() & (~pl.col(col).is_in(list(allowed_set)))
            else:
                fail_expr = pl.col(col).is_null() | (~pl.col(col).is_in(list(allowed_set)))
            failed_df = self.df.filter(fail_expr)
            failed = failed_df.height
            return (
                CheckResult(
                    name=name,
                    check_type=ctype,
                    passed=failed == 0,
                    failed_count=failed,
                    total_rows=total,
                    details=f"'{col}' must be in {sorted(allowed_set)}",
                ),
                failed_df.head(sample_limit) if failed else self.df.head(0),
            )

        if ctype == "regex":
            pattern = str(chk.get("pattern", "") or "")
            if not pattern:
                raise ValueError("regex check requires 'pattern'")
            # Coerce to string for matching
            s_expr = pl.col(col).cast(pl.Utf8, strict=False)
            if allow_null:
                fail_expr = pl.col(col).is_not_null() & (~s_expr.str.contains(pattern))
            else:
                fail_expr = pl.col(col).is_null() | (~s_expr.str.contains(pattern))
            failed_df = self.df.filter(fail_expr)
            failed = failed_df.height
            return (
                CheckResult(
                    name=name,
                    check_type=ctype,
                    passed=failed == 0,
                    failed_count=failed,
                    total_rows=total,
                    details=f"'{col}' must match /{pattern}/",
                ),
                failed_df.head(sample_limit) if failed else self.df.head(0),
            )

        if ctype == "fk":
            ref_dataset = str(chk.get("ref_dataset", "") or "")
            ref_column = str(chk.get("ref_column", "") or "")
            if not ref_dataset or not ref_column:
                raise ValueError("fk check requires 'ref_dataset' and 'ref_column'")
            if ref_dataset not in self.related_dfs:
                raise ValueError(f"Related dataset '{ref_dataset}' not loaded")
            ref_df = self.related_dfs[ref_dataset]
            if ref_column not in ref_df.columns:
                raise ValueError(f"Reference column '{ref_column}' not found in '{ref_dataset}'")

            left = self.df.select([pl.all()])
            right_keys = ref_df.select(pl.col(ref_column).alias(col)).unique()

            if allow_null:
                candidates = left.filter(pl.col(col).is_not_null())
            else:
                # Nulls are failures too
                candidates = left

            missing = candidates.join(right_keys, on=col, how="anti")
            if not allow_null:
                missing_nulls = left.filter(pl.col(col).is_null())
                missing = pl.concat([missing, missing_nulls], how="vertical_relaxed")

            failed = missing.height
            return (
                CheckResult(
                    name=name,
                    check_type=ctype,
                    passed=failed == 0,
                    failed_count=failed,
                    total_rows=total,
                    details=f"'{col}' must exist in {ref_dataset}.{ref_column}",
                ),
                missing.head(sample_limit) if failed else self.df.head(0),
            )

        raise ValueError(f"Unsupported check type: {ctype}")

