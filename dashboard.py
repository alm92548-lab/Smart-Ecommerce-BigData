"""Read-only dashboard for Smart E-commerce Sales Analytics & Prediction."""
from pathlib import Path
from datetime import datetime

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"

st.set_page_config(page_title="Smart E-commerce Analytics", page_icon="📊", layout="wide")


@st.cache_data(show_spinner="Reading historical sales...")
def load_history(path, version):
    df = pd.read_parquet(path, columns=[
        "Invoice", "StockCode", "Description", "Country", "Quantity",
        "InvoiceDate", "TotalSales"
    ])
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    return df


@st.cache_data(show_spinner=False, max_entries=512)
def load_batch(path, version):
    return pd.read_parquet(path)


def completed_batches():
    directory = OUTPUT / "integrated_results"
    if not directory.is_dir():
        return []
    batches = []
    for path in directory.glob("batch_*"):
        marker = path / "_SUCCESS"
        try:
            batch_id = int(path.name.split("_")[-1])
            if marker.is_file():
                batches.append((batch_id, path, marker.stat().st_mtime_ns))
        except (ValueError, OSError):
            continue
    return sorted(batches, key=lambda item: item[0])


def read_recent_batches(limit):
    batches = completed_batches()
    frames = []
    skipped = 0
    for batch_id, path, version in batches[-limit:]:
        try:
            frame = load_batch(str(path), version)
            frame["BatchID"] = batch_id
            frames.append(frame)
        except Exception:
            skipped += 1
    if skipped:
        st.warning(f"{skipped} batch(es) could not be read; displayed results exclude them.")
    if not frames:
        return pd.DataFrame(), len(batches)
    df = pd.concat(frames, ignore_index=True)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    return df.sort_values(["BatchID", "InvoiceDate"], ascending=False), len(batches)


def metrics(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)


def historical_page():
    st.header("Historical sales")
    st.caption("Task 1 · Cleaned historical transactions produced by Spark SQL")
    path = OUTPUT / "cleaned_data"
    if not path.is_dir():
        st.info("Run batch_processing.py first to create output/cleaned_data.")
        return
    try:
        marker = path / "_SUCCESS"
        version = marker.stat().st_mtime_ns if marker.exists() else path.stat().st_mtime_ns
        df = load_history(str(path), version)
    except Exception as exc:
        st.error(f"Could not read historical data: {exc}")
        return
    countries = sorted(df["Country"].dropna().unique().tolist())
    selected = st.multiselect("Filter by country (empty = all countries)", countries)
    if selected:
        df = df[df["Country"].isin(selected)]
    if df.empty:
        st.info("No matching transactions.")
        return
    metrics([
        ("Transaction lines", f"{len(df):,}"),
        ("Unique invoices", f"{df['Invoice'].nunique():,}"),
        ("Units sold", f"{df['Quantity'].sum():,.0f}"),
        ("Revenue", f"£{df['TotalSales'].sum():,.2f}"),
    ])
    st.subheader("Monthly revenue")
    monthly = df.dropna(subset=["InvoiceDate"]).copy()
    monthly["Month"] = monthly["InvoiceDate"].dt.to_period("M").astype(str)
    monthly = monthly.groupby("Month", as_index=True)["TotalSales"].sum().sort_index()
    st.line_chart(monthly.rename("Revenue (£)"))
    left, right = st.columns(2)
    with left:
        st.subheader("Top 10 products by units sold")
        top = df.groupby("Description")["Quantity"].sum().nlargest(10)
        st.bar_chart(top.rename("Units sold"))
        st.dataframe(top.rename("Units sold"), use_container_width=True)
    with right:
        st.subheader("Top 10 countries by revenue")
        top = df.groupby("Country")["TotalSales"].sum().nlargest(10)
        st.bar_chart(top.rename("Revenue (£)"))
        st.dataframe(top.rename("Revenue (£)"), use_container_width=True)
    st.subheader("Sample transactions")
    st.dataframe(df.head(100), use_container_width=True, hide_index=True)


def live_page():
    st.header("Live sales & predictions")
    st.caption("Tasks 2 + 3 · Simulated orders processed by the integrated Spark application")
    limit = st.selectbox("Number of recent completed batches to display", [10, 20, 50, 100], index=1)
    auto = st.checkbox("Auto-refresh every 5 seconds", value=True)

    @st.fragment(run_every="5s" if auto else None)
    def live_panel():
        st.button("Refresh now", key="live_refresh")
        df, total_batches = read_recent_batches(limit)
        st.caption(f"Last refresh: {datetime.now():%H:%M:%S} · {total_batches:,} completed batches on disk. Updates appear after Spark saves each batch.")
        if df.empty:
            st.info("No completed integrated batches found. Run integrated_streaming.py and event_generator.py to generate results.")
            return
        st.caption(f"Showing {df['BatchID'].nunique()} recent batches only; totals below are for this window, not lifetime totals.")
        metrics([
            ("Orders", f"{len(df):,}"),
            ("Units sold", f"{df['ActualQuantity'].sum():,.0f}"),
            ("Simulated revenue", f"£{df['TotalSales'].sum():,.2f}"),
            ("Latest batch", str(df['BatchID'].max())),
        ])
        st.subheader("Revenue per batch")
        st.line_chart(df.groupby("BatchID")["TotalSales"].sum().sort_index().rename("Revenue (£)"))
        st.subheader("Actual vs predicted quantities per batch")
        quantity = df.groupby("BatchID")[["ActualQuantity", "PredictedQuantity"]].sum().sort_index()
        st.line_chart(quantity.rename(columns={"ActualQuantity": "Actual", "PredictedQuantity": "Predicted"}))
        st.subheader("Latest processed orders")
        columns = ["InvoiceDate", "StockCode", "Description", "Country", "Price", "ActualQuantity", "PredictedQuantity", "TotalSales", "BatchID"]
        st.dataframe(df[columns].head(100), use_container_width=True, hide_index=True)
        st.caption("Orders are simulated. Actual vs predicted values here verify integration, not model accuracy on real orders.")

    live_panel()


def model_page():
    st.header("Machine learning evaluation")
    st.caption("Task 3 · Recorded metrics from the historical evaluation runs on the same date-based split")
    comparison = pd.DataFrame({
        "MAE": [13.426, 9.261],
        "RMSE": [187.766, 187.399],
        "R²": [-0.00244, 0.00147],
    }, index=["Random Forest V1", "Random Forest V2"])
    metrics([
        ("V2 MAE", "9.261"),
        ("MAE reduction vs V1", f"{(1 - 9.261 / 13.426):.1%}"),
        ("V2 R²", "0.00147"),
    ])
    st.dataframe(comparison, use_container_width=True)
    st.subheader("Mean absolute error (lower is better)")
    st.bar_chart(pd.Series({
        "V1": 13.426, "V2": 9.261,
        "Mean baseline": 13.329, "Median baseline": 10.523
    }, name="MAE"))
    st.warning("V2 improves MAE, but R² remains close to zero and RMSE remains high. Extreme purchase quantities are difficult to predict.")
    st.caption("These values are recorded experiment results, not recalculated when new simulated orders arrive.")
    st.subheader("Recent model predictions")
    df, _ = read_recent_batches(20)
    if df.empty:
        st.info("Run the integrated streaming system to view saved predictions.")
        return
    st.dataframe(df[["StockCode", "Country", "ActualQuantity", "PredictedQuantity", "Price"]].head(50), use_container_width=True, hide_index=True)


st.title("Smart E-commerce Analytics")
st.caption("Apache Spark · Batch processing · Structured Streaming · Machine Learning")
with st.sidebar:
    st.header("Project dashboard")
    page = st.radio("Navigation", ["Historical Analytics", "Live Analytics", "Machine Learning"])
    st.divider()
    st.caption("Read-only visualization of Spark outputs. No changes to datasets, models or checkpoints.")
    st.caption("Live mode reads completed Parquet batches; Spark itself runs separately in Docker.")

if page == "Historical Analytics":
    historical_page()
elif page == "Live Analytics":
    live_page()
else:
    model_page()
