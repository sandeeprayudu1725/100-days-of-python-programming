import io
import os
import re

import pandas as pd
import polars as pl
import streamlit as st
import yaml

from dq_engine import DQEngine, detect_delimiter

# -----------------------------
# TD Colours
# -----------------------------
TD_GREEN = "#00853F"
TD_DARK = "#004C2E"
TD_LIGHT = "#E6F4EA"
TD_ACCENT = "#00A862"
TD_DANGER = "#D11A2A"
TD_WARN = "#F5A623"
TD_BG = "#F5F7F8"
TD_TEXT = "#1A1A1A"


# -----------------------------
# Helper functions
# -----------------------------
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


def is_csv_like(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in [".csv", ".txt", ".dat", ".tsv", ".psv"]


def inject_td_styles():
    st.markdown(
        f"""
        <style>
        html, body {{
            background-color: {TD_BG};
            color: {TD_TEXT};
            font-family: "Segoe UI", system-ui, sans-serif;
        }}
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 1.5rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def create_excel_bytes(summary_df: pl.DataFrame, failed_samples: dict) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        summary_df.to_pandas().to_excel(writer, index=False, sheet_name="Summary")

        for check_name, df_fail in failed_samples.items():
            if df_fail is None or df_fail.height == 0:
                continue
            safe_name = re.sub(r"[^A-Za-z0-9_]", "_", str(check_name))[:31] or "Check"
            df_fail.to_pandas().to_excel(writer, index=False, sheet_name=safe_name)

    buffer.seek(0)
    return buffer.getvalue()


# -----------------------------
# Main App
# -----------------------------
def main():
    st.set_page_config(
        page_title="TD Data Quality Checks",
        layout="wide",
    )
    inject_td_styles()

    st.title("TD Data Quality Checks")

    # Sidebar
    st.sidebar.markdown("### ⚙️ Configuration")
    yaml_file = st.sidebar.file_uploader("Upload DQ YAML config", type=["yml", "yaml"])
    run_btn = st.sidebar.button("Run DQ Checks", type="primary")

    if not yaml_file:
        st.info("Please upload a YAML configuration file.")
        return

    # Load YAML
    try:
        config = yaml.safe_load(yaml_file.read().decode("utf-8"))
    except Exception as e:
        st.error(f"Invalid YAML: {e}")
        return

    # Initialise engine
    try:
        engine = DQEngine(config)
        if engine.df is None:
            engine._load_main_dataset()
        engine._load_related_datasets()
    except Exception as e:
        st.error(f"Failed to load datasets: {e}")
        return

    # -----------------------------
    # MAIN DATA PREVIEW
    # -----------------------------
    st.markdown("## Main Data")

    data_src = config.get("data_source", {}) or {}
    data_path = data_src.get("path", "")
    main_file = os.path.basename(data_path) if data_path else "Main Dataset"

    main_delim = "N/A"
    main_enc = "N/A"
    if data_path and is_csv_like(data_path):
        cfg = str(data_src.get("delimiter", "auto")).lower()
        main_delim = detect_delimiter(data_path) if cfg == "auto" else str(data_src.get("delimiter"))
        main_enc = detect_encoding(data_path)

    with st.expander(f"📄 Preview Main Dataset — {main_file}", expanded=False):
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"**Rows:** `{engine.df.height}`")
        c2.markdown(f"**Delimiter:** `{main_delim}`")
        c3.markdown(f"**Encoding:** `{main_enc}`")

        st.dataframe(engine.df.head(50).to_pandas(), use_container_width=True)

    # -----------------------------
    # RELATED DATASETS PREVIEW
    # -----------------------------
    st.markdown("## Related Datasets")

    if not engine.related_dfs:
        st.info("No related datasets configured.")
    else:
        related_cfg = config.get("related_datasets", {}) or {}

        for name, rdf in engine.related_dfs.items():
            src = related_cfg.get(name, {}) or {}
            path = src.get("path", "")
            file_name = os.path.basename(path) if path else name

            r_delim = "N/A"
            r_enc = "N/A"
            if path and is_csv_like(path):
                cfg = str(src.get("delimiter", "auto")).lower()
                r_delim = detect_delimiter(path) if cfg == "auto" else str(src.get("delimiter"))
                r_enc = detect_encoding(path)

            with st.expander(f"📄 {name} — {file_name}", expanded=False):
                c1, c2, c3 = st.columns(3)
                c1.markdown(f"**Rows:** `{rdf.height}`")
                c2.markdown(f"**Delimiter:** `{r_delim}`")
                c3.markdown(f"**Encoding:** `{r_enc}`")

                st.dataframe(rdf.head(50).to_pandas(), use_container_width=True)

    # -----------------------------
    # RUN CHECKS
    # -----------------------------
    if not run_btn:
        st.warning("Click **Run DQ Checks** to execute validations.")
        return

    summary_df, failed_samples = engine.run_checks()

    # Add file info into summary
    summary_df = summary_df.with_columns(
        [
            pl.lit(main_file).alias("file_name"),
            pl.lit(main_delim).alias("delimiter"),
            pl.lit(main_enc).alias("encoding"),
        ]
    )

    excel_data = create_excel_bytes(summary_df, failed_samples)

    st.markdown("## DQ Summary")
    st.dataframe(summary_df.to_pandas(), use_container_width=True)

    st.download_button(
        "📥 Download DQ Evidence (Excel)",
        data=excel_data,
        file_name=f"DQ_Evidence_{engine.dataset_name}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


if __name__ == "__main__":
    main()

