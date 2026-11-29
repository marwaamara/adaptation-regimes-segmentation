"""
Stage 1: Data Ingestion — RFM Transformation + Z-score Normalization.

Transforms raw transaction records into per-customer feature vectors
v = [R, F, M]^T with Z-score normalization for numerical stability.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import Tuple


def compute_rfm(transactions: pd.DataFrame, reference_date: str) -> pd.DataFrame:
    """
    Compute Recency, Frequency, Monetary values per customer.

    Parameters
    ----------
    transactions : pd.DataFrame
        Must contain columns: Customer ID, InvoiceDate, Invoice, Revenue.
    reference_date : str or pd.Timestamp
        The reference point for recency calculation.

    Returns
    -------
    pd.DataFrame with columns [CustomerID, Recency, Frequency, Monetary].
    """
    ref = pd.to_datetime(reference_date)

    rfm = transactions.groupby("Customer ID").agg(
        Recency=("InvoiceDate", lambda x: (ref - x.max()).days),
        Frequency=("Invoice", "nunique"),
        Monetary=("Revenue", "sum"),
    ).reset_index()

    rfm.rename(columns={"Customer ID": "CustomerID"}, inplace=True)

    # Ensure no negative or zero monetary (edge-case guard)
    rfm = rfm[rfm["Monetary"] > 0].reset_index(drop=True)

    return rfm


def normalize_rfm(
    rfm: pd.DataFrame, scaler: StandardScaler = None
) -> Tuple[np.ndarray, StandardScaler]:
    """
    Z-score normalize the RFM features.

    Parameters
    ----------
    rfm : pd.DataFrame
        Must contain columns [Recency, Frequency, Monetary].
    scaler : StandardScaler, optional
        If provided, transform using this fitted scaler (for baselines that
        freeze the scaler). If None, fit a new scaler.

    Returns
    -------
    X : np.ndarray of shape (n_customers, 3)
        Normalized RFM vectors.
    scaler : StandardScaler
        The fitted scaler (new or reused).
    """
    features = rfm[["Recency", "Frequency", "Monetary"]].values.astype(np.float64)

    if scaler is None:
        scaler = StandardScaler()
        X = scaler.fit_transform(features)
    else:
        X = scaler.transform(features)

    return X, scaler


def compute_windowed_rfm(
    transactions: pd.DataFrame, period: pd.Period
) -> pd.DataFrame:
    """
    Compute RFM for a specific month window.

    Uses transactions up to the end of `period` to compute recency,
    but only counts frequency/monetary within the period.

    Parameters
    ----------
    transactions : pd.DataFrame
        Full transaction log.
    period : pd.Period
        The month to compute RFM for.

    Returns
    -------
    pd.DataFrame with RFM values for customers active in this period.
    """
    # Transactions within this month
    mask = transactions["YearMonth"] == period
    month_txns = transactions[mask]

    if month_txns.empty:
        return pd.DataFrame(columns=["CustomerID", "Recency", "Frequency", "Monetary"])

    # Reference date = last day of the period + 1
    ref_date = period.end_time + pd.Timedelta(days=1)

    return compute_rfm(month_txns, ref_date)
