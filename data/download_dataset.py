"""
Stage 0: Dataset Acquisition — Download and clean the Online Retail II dataset.
"""
import os
import zipfile
import requests
import pandas as pd

from config import DATA_DIR, DATASET_URL, DATASET_FILENAME


def download_if_needed() -> str:
    """Download the Online Retail II zip from UCI if not already cached."""
    zip_path = os.path.join(DATA_DIR, "online_retail_ii.zip")
    xlsx_path = os.path.join(DATA_DIR, DATASET_FILENAME)

    if os.path.exists(xlsx_path):
        return xlsx_path

    if not os.path.exists(zip_path):
        print("Downloading Online Retail II dataset from UCI...")
        resp = requests.get(DATASET_URL, stream=True, timeout=120)
        resp.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Downloaded to {zip_path}")

    # Extract
    with zipfile.ZipFile(zip_path, "r") as zf:
        # Find the xlsx file inside the zip
        xlsx_names = [n for n in zf.namelist() if n.endswith(".xlsx")]
        if not xlsx_names:
            raise FileNotFoundError("No .xlsx file found in the downloaded zip.")
        zf.extract(xlsx_names[0], DATA_DIR)
        extracted = os.path.join(DATA_DIR, xlsx_names[0])
        if extracted != xlsx_path:
            os.rename(extracted, xlsx_path)

    print(f"Extracted to {xlsx_path}")
    return xlsx_path


def load_online_retail() -> pd.DataFrame:
    """
    Load, concatenate both sheets, and clean the Online Retail II dataset.

    Returns
    -------
    pd.DataFrame with columns:
        Invoice, StockCode, Description, Quantity, InvoiceDate,
        Price, Customer ID, Country, YearMonth
    """
    xlsx_path = download_if_needed()

    print("Reading Excel sheets (this may take a moment)...")
    sheet1 = pd.read_excel(xlsx_path, sheet_name="Year 2009-2010", engine="openpyxl")
    sheet2 = pd.read_excel(xlsx_path, sheet_name="Year 2010-2011", engine="openpyxl")
    df = pd.concat([sheet1, sheet2], ignore_index=True)

    # ── Cleaning ──────────────────────────────────────────────────
    initial_rows = len(df)

    # Drop rows without a customer ID
    df = df.dropna(subset=["Customer ID"])

    # Remove cancelled invoices (start with 'C')
    df = df[~df["Invoice"].astype(str).str.startswith("C")]

    # Keep only positive quantities and prices
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]

    # Add revenue column
    df["Revenue"] = df["Quantity"] * df["Price"]

    # Parse dates and add YearMonth for temporal splitting
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["YearMonth"] = df["InvoiceDate"].dt.to_period("M")

    print(f"Cleaned dataset: {len(df):,} rows (removed {initial_rows - len(df):,})")
    print(f"Date range: {df['InvoiceDate'].min()} to {df['InvoiceDate'].max()}")
    print(f"Unique customers: {df['Customer ID'].nunique():,}")

    return df


if __name__ == "__main__":
    df = load_online_retail()
    print(df.head())
    print(f"\nMonthly distribution:\n{df['YearMonth'].value_counts().sort_index()}")
