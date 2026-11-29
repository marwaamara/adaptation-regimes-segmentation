"""
Temporal Simulator — Month-by-month streaming simulation.

Splits the Online Retail II dataset into monthly windows and provides
customer history sequences for LSTM training. Detects and optionally
amplifies concept drift events.
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from typing import List, Tuple, Dict, Optional

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.stage1_ingestion import compute_windowed_rfm, normalize_rfm


class TemporalSimulator:
    """Manages month-by-month data streaming and customer history."""

    def __init__(self, transactions: pd.DataFrame, n_months: int = 12):
        self.transactions = transactions
        self.n_months = n_months

        # Get sorted list of available months
        all_months = sorted(transactions["YearMonth"].unique())

        # Select the last n_months with sufficient data
        # Filter to months with at least 100 customers
        valid_months = []
        for m in all_months:
            mask = transactions["YearMonth"] == m
            n_customers = transactions[mask]["Customer ID"].nunique()
            if n_customers >= 100:
                valid_months.append(m)

        if len(valid_months) < n_months:
            print(f"Warning: Only {len(valid_months)} months with sufficient data "
                  f"(requested {n_months}). Using all available.")
            self.months = valid_months
        else:
            self.months = valid_months[-n_months:]

        print(f"Temporal simulation: {len(self.months)} months from "
              f"{self.months[0]} to {self.months[-1]}")

        # Cache monthly RFM data
        self._monthly_rfm: Dict[pd.Period, pd.DataFrame] = {}
        self._monthly_raw: Dict[pd.Period, np.ndarray] = {}

    def get_monthly_rfm(self, month_idx: int) -> pd.DataFrame:
        """Get RFM DataFrame for a specific month index."""
        period = self.months[month_idx]

        if period not in self._monthly_rfm:
            rfm = compute_windowed_rfm(self.transactions, period)
            self._monthly_rfm[period] = rfm

        return self._monthly_rfm[period]

    def get_monthly_data(
        self, month_idx: int
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Get RFM DataFrame and raw feature array for a month.

        Returns
        -------
        rfm : pd.DataFrame with [CustomerID, Recency, Frequency, Monetary]
        raw_features : (N, 3) unnormalized RFM values
        """
        rfm = self.get_monthly_rfm(month_idx)
        raw = rfm[["Recency", "Frequency", "Monetary"]].values.astype(np.float64)
        return rfm, raw

    def build_customer_sequences(
        self,
        month_idx: int,
        seq_length: int = 3,
    ) -> Tuple[List[np.ndarray], List[int]]:
        """
        Build normalized RFM sequences for LSTM training.

        For each customer present in month_idx and at least `seq_length`
        prior months, construct a sequence of normalized RFM vectors.

        Parameters
        ----------
        month_idx : current month index (0-based)
        seq_length : number of historical months needed

        Returns
        -------
        sequences : list of arrays, each shape (seq_length+1, 3)
            The +1 includes the current month as prediction target.
        customer_ids : corresponding customer IDs
        """
        if month_idx < seq_length:
            return [], []

        # Collect RFM for each relevant month
        monthly_rfm_dfs = {}
        for i in range(month_idx - seq_length, month_idx + 1):
            rfm = self.get_monthly_rfm(i)
            monthly_rfm_dfs[i] = rfm.set_index("CustomerID")

        # Find customers present in all required months
        customer_sets = [
            set(monthly_rfm_dfs[i].index)
            for i in range(month_idx - seq_length, month_idx + 1)
        ]
        common_customers = set.intersection(*customer_sets)

        if not common_customers:
            return [], []

        sequences = []
        customer_ids = []

        for cid in common_customers:
            seq = []
            for i in range(month_idx - seq_length, month_idx + 1):
                row = monthly_rfm_dfs[i].loc[cid]
                seq.append([row["Recency"], row["Frequency"], row["Monetary"]])
            sequences.append(np.array(seq, dtype=np.float64))
            customer_ids.append(cid)

        # Normalize sequences (Z-score across all values in batch)
        if sequences:
            all_vals = np.vstack(sequences)
            mean = all_vals.mean(axis=0)
            std = all_vals.std(axis=0) + 1e-10
            sequences = [(s - mean) / std for s in sequences]

        return sequences, list(customer_ids)

    def detect_drift(self, month_idx: int) -> Dict[str, float]:
        """
        Detect concept drift between consecutive months using
        Kolmogorov-Smirnov test on each RFM dimension.

        Returns dict with ks_statistic and p_value (averaged over dimensions).
        """
        if month_idx < 1:
            return {"ks_statistic": 0.0, "p_value": 1.0}

        _, prev_raw = self.get_monthly_data(month_idx - 1)
        _, curr_raw = self.get_monthly_data(month_idx)

        ks_stats, p_vals = [], []
        for dim in range(3):
            stat, pval = ks_2samp(prev_raw[:, dim], curr_raw[:, dim])
            ks_stats.append(stat)
            p_vals.append(pval)

        return {
            "ks_statistic": float(np.mean(ks_stats)),
            "p_value": float(np.mean(p_vals)),
        }

    @property
    def num_months(self) -> int:
        return len(self.months)
