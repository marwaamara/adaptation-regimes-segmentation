"""
Stage 6: Output Generation — Segment Labels and Profile Generation.

Transforms cluster assignments into actionable segment profiles
with human-readable labels and summary statistics.
"""
import numpy as np
import pandas as pd
from typing import Dict


def generate_profiles(rfm: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """
    Generate descriptive segment profiles from cluster labels.

    Parameters
    ----------
    rfm : pd.DataFrame
        Must contain columns [CustomerID, Recency, Frequency, Monetary].
    labels : (N,) cluster assignments.

    Returns
    -------
    pd.DataFrame with one row per segment, columns:
        Segment, Size, Pct, MeanRecency, MeanFrequency, MeanMonetary, Label
    """
    df = rfm.copy()
    df["Segment"] = labels

    profiles = df.groupby("Segment").agg(
        Size=("CustomerID", "count"),
        MeanRecency=("Recency", "mean"),
        MeanFrequency=("Frequency", "mean"),
        MeanMonetary=("Monetary", "mean"),
    ).reset_index()

    profiles["Pct"] = (profiles["Size"] / profiles["Size"].sum() * 100).round(1)

    # Assign human-readable labels based on RFM characteristics
    profiles["Label"] = profiles.apply(_assign_label, axis=1)

    # Sort by monetary value descending
    profiles = profiles.sort_values("MeanMonetary", ascending=False).reset_index(drop=True)

    return profiles


def _assign_label(row: pd.Series) -> str:
    """Heuristic label assignment based on RFM profile."""
    r = row["MeanRecency"]
    f = row["MeanFrequency"]
    m = row["MeanMonetary"]

    # Get relative positions (will be refined by segment rank)
    if f > 5 and m > 500:
        if r < 30:
            return "Champions"
        else:
            return "At-Risk High-Value"
    elif f > 3 and m > 200:
        if r < 60:
            return "Loyal Customers"
        else:
            return "Needs Attention"
    elif r < 30:
        return "Recent Customers"
    elif r > 180:
        return "Dormant"
    else:
        return "Average Customers"


def format_profiles_table(profiles: pd.DataFrame) -> str:
    """Format profiles as a readable text table for logging."""
    lines = [
        f"{'Segment':<4} {'Label':<22} {'Size':>6} {'%':>6} "
        f"{'Recency':>8} {'Frequency':>10} {'Monetary':>10}"
    ]
    lines.append("-" * 72)

    for _, row in profiles.iterrows():
        lines.append(
            f"{int(row['Segment']):<4} {row['Label']:<22} {int(row['Size']):>6} "
            f"{row['Pct']:>5.1f}% {row['MeanRecency']:>8.1f} "
            f"{row['MeanFrequency']:>10.1f} {row['MeanMonetary']:>10.1f}"
        )

    return "\n".join(lines)
