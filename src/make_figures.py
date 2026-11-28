"""Generate static figures for the research report.

Run from the project root:  python -m src.make_figures
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram

from src import clustering, config, data_prep, features

PALETTE = ["#1f4e79", "#e07b39", "#2a9d8f", "#8e5ea2", "#c44e52"]
sns.set_theme(style="whitegrid", font_scale=1.0)


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / f"{name}.png", dpi=170)
    plt.close(fig)


def eda_figures(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    sns.histplot(df["age"], bins=25, color=PALETTE[0], ax=ax[0])
    ax[0].set(title="Client age distribution", xlabel="Age")
    sns.histplot(df["total_spend"] / 1e6, bins=30, color=PALETTE[1], ax=ax[1])
    ax[1].set(title="Total spend per client", xlabel="Total spend (USD million)")
    save(fig, "eda_age_spend")

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    for a, (col, title) in zip(
        ax,
        [("acquisition_purpose", "Acquisition purpose"),
         ("loan_applied", "Loan applied"),
         ("referral_channel", "Referral channel")],
    ):
        order = df[col].value_counts().index
        sns.countplot(data=df, x=col, order=order, hue=col, palette=PALETTE[: df[col].nunique()], legend=False, ax=a)
        a.set(title=title, xlabel="", ylabel="Clients")
    save(fig, "eda_categoricals")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    top = df["country"].value_counts().head(10)
    sns.barplot(x=top.values, y=top.index, color=PALETTE[0], ax=ax[0])
    ax[0].set(title="Clients by country", xlabel="Clients", ylabel="")
    top_r = df["region"].value_counts().head(10)
    sns.barplot(x=top_r.values, y=top_r.index, color=PALETTE[2], ax=ax[1])
    ax[1].set(title="Top 10 regions", xlabel="Clients", ylabel="")
    save(fig, "eda_geography")

    ct = pd.crosstab(df["client_type"], df["acquisition_purpose"], normalize="index") * 100
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ct.plot(kind="bar", stacked=True, color=PALETTE[:2], ax=ax[0], rot=0)
    ax[0].set(title="Purpose by client type (%)", xlabel="", ylabel="%")
    lt = pd.crosstab(df["client_type"], df["loan_applied"], normalize="index") * 100
    lt.plot(kind="bar", stacked=True, color=PALETTE[2:4], ax=ax[1], rot=0)
    ax[1].set(title="Loan application by client type (%)", xlabel="", ylabel="%")
    save(fig, "eda_client_type")

    cols = ["age", "satisfaction_score", "n_units", "total_spend", "avg_price", "office_share"]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Correlation of numeric features")
    save(fig, "eda_correlation")


def model_figures(df: pd.DataFrame, X: np.ndarray) -> None:
    k_table = pd.read_csv(config.PROCESSED_DIR / "k_selection.csv")
    k = config.N_CLUSTERS

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(k_table["k"], k_table["inertia"], marker="o", color=PALETTE[0])
    ax[0].axvline(k, ls="--", color=PALETTE[4])
    ax[0].set(title="Elbow method", xlabel="Number of clusters", ylabel="Inertia")
    ax[1].plot(k_table["k"], k_table["silhouette_kmeans"], marker="o", label="K-Means", color=PALETTE[0])
    ax[1].plot(k_table["k"], k_table["silhouette_hierarchical"], marker="s", label="Hierarchical (Ward)", color=PALETTE[1])
    ax[1].axvline(k, ls="--", color=PALETTE[4])
    ax[1].set(title="Silhouette score", xlabel="Number of clusters", ylabel="Score")
    ax[1].legend()
    save(fig, "model_selection")

    fig, ax = plt.subplots(figsize=(9, 4))
    dendrogram(clustering.ward_linkage(X), truncate_mode="lastp", p=30,
               leaf_rotation=90, color_threshold=None, above_threshold_color="#555555", ax=ax)
    ax.set(title="Ward dendrogram (random sample of 300 clients)", ylabel="Distance")
    save(fig, "dendrogram")

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for i, seg in enumerate(df.groupby("segment")["cluster"].first().sort_values().index):
        sub = df[df["segment"] == seg]
        ax.scatter(sub["pca_1"], sub["pca_2"], s=10, alpha=0.6, label=seg, color=PALETTE[i])
    ax.set(title="K-Means segments in PCA space", xlabel="Component 1", ylabel="Component 2")
    ax.legend(markerscale=2)
    save(fig, "pca_segments")

    prof_cols = {
        "age": "Age", "satisfaction_score": "Satisfaction", "n_units": "Units",
        "total_spend": "Total spend", "avg_price": "Unit price", "office_share": "Office share",
    }
    z = df.groupby("segment")[list(prof_cols)].mean().rename(columns=prof_cols)
    z = (z - df[list(prof_cols)].mean().rename(prof_cols)) / df[list(prof_cols)].std().rename(prof_cols)
    flags = pd.DataFrame({
        "Investment %": df.groupby("segment")["acquisition_purpose"].apply(lambda s: (s == "Investment").mean()),
        "Loan %": df.groupby("segment")["loan_applied"].apply(lambda s: (s == "Yes").mean()),
        "Corporate %": df.groupby("segment")["client_type"].apply(lambda s: (s == "Corporate").mean()),
        "International %": df.groupby("segment")["country"].apply(lambda s: (s != "USA").mean()),
    })
    # Binary shares use the client-level standard deviation sqrt(p * (1 - p))
    overall = pd.Series({
        "Investment %": (df["acquisition_purpose"] == "Investment").mean(),
        "Loan %": (df["loan_applied"] == "Yes").mean(),
        "Corporate %": (df["client_type"] == "Corporate").mean(),
        "International %": (df["country"] != "USA").mean(),
    })
    zf = (flags - overall) / np.sqrt(overall * (1 - overall))
    full = pd.concat([z, zf], axis=1)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    sns.heatmap(full, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, cbar_kws={"label": "Standardised difference"})
    ax.set(title="Segment profile relative to all clients", ylabel="")
    save(fig, "segment_heatmap")


def main() -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    seg = pd.read_csv(config.SEGMENTED_FILE)
    eda_figures(seg)
    X, _, _ = features.build_feature_matrix(data_prep.load_client_table())
    model_figures(seg, X)
    print("Figures saved to", config.FIGURES_DIR)


if __name__ == "__main__":
    main()
