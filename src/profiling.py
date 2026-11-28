"""Cluster profiling and business segment naming."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def profile_clusters(df: pd.DataFrame, label_col: str = "cluster") -> pd.DataFrame:
    """Compute descriptive statistics for every cluster."""
    g = df.groupby(label_col)
    prof = pd.DataFrame(
        {
            "clients": g.size(),
            "share_pct": g.size() / len(df) * 100,
            "avg_age": g["age"].mean(),
            "avg_satisfaction": g["satisfaction_score"].mean(),
            "avg_units": g["n_units"].mean(),
            "avg_total_spend": g["total_spend"].mean(),
            "avg_unit_price": g["avg_price"].mean(),
            "office_share_pct": g["office_share"].mean() * 100,
            "corporate_pct": g["client_type"].apply(lambda s: (s == "Corporate").mean() * 100),
            "investment_pct": g["acquisition_purpose"].apply(lambda s: (s == "Investment").mean() * 100),
            "loan_pct": g["loan_applied"].apply(lambda s: (s == "Yes").mean() * 100),
            "international_pct": g["country"].apply(lambda s: (s != "USA").mean() * 100),
            "top_country": g["country"].agg(lambda s: s.value_counts().index[0]),
            "top_region": g["region"].agg(lambda s: s.value_counts().index[0]),
            "top_referral": g["referral_channel"].agg(lambda s: s.value_counts().index[0]),
        }
    )
    return prof.round(2)


def _z(s: pd.Series) -> pd.Series:
    """Z-score across clusters (zero if all clusters are equal)."""
    return (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 0 else s * 0


def name_segments(prof: pd.DataFrame) -> dict:
    """Map each cluster id to a name that reflects its measured behaviour.

    Names are scored from the cluster profile (units bought, office share,
    price level, total spend) and assigned with the Hungarian algorithm so
    that every name is used at most once.
    """
    scores = pd.DataFrame(
        {
            "Portfolio Accumulators": _z(prof["avg_units"]),
            "Office-Focused Buyers": _z(prof["office_share_pct"]),
            "Premium Apartment Buyers": _z(prof["avg_unit_price"]) - _z(prof["office_share_pct"]),
            "Value Apartment Buyers": -_z(prof["avg_total_spend"]) - _z(prof["office_share_pct"]),
        }
    )
    rows, cols = linear_sum_assignment(-scores.to_numpy())
    mapping = {scores.index[r]: scores.columns[c] for r, c in zip(rows, cols)}
    # Any cluster left without a name is a mainstream group
    extra = 1
    for cid in prof.index:
        if cid not in mapping:
            mapping[cid] = f"Mainstream Buyers {extra}"
            extra += 1
    return mapping


def describe_segment(row: pd.Series, overall: pd.Series) -> str:
    """Create a short factual description of a segment."""
    parts = [
        f"{row['share_pct']:.0f}% of clients",
        f"average age {row['avg_age']:.0f}",
        f"{row['investment_pct']:.0f}% investment purchases",
        f"{row['loan_pct']:.0f}% loan applicants",
        f"{row['international_pct']:.0f}% international",
        f"average spend ${row['avg_total_spend'] / 1e6:.2f}M across {row['avg_units']:.1f} units",
    ]
    return "; ".join(parts) + "."
