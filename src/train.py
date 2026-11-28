"""End-to-end training pipeline.

Run from the project root:  python -m src.train
"""
import json

import joblib
import numpy as np
import pandas as pd

from src import clustering, config, data_prep, features, profiling


def main() -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Cleaning and client-level table
    df = data_prep.load_client_table()
    print(f"Client table: {df.shape[0]} rows, {df.shape[1]} columns")

    # 2-3. Encoding and scaling
    X, feature_names, scaler = features.build_feature_matrix(df)

    # 4-5. Model selection over a range of k
    k_table = clustering.evaluate_k_range(X)
    k_table.to_csv(config.PROCESSED_DIR / "k_selection.csv", index=False)
    print(k_table.round(3).to_string(index=False))

    # Final models
    k = config.N_CLUSTERS
    km, hc = clustering.fit_final_models(X, k)
    df["cluster"] = km.labels_
    df["hier_cluster"] = hc.labels_

    # 6. Interpretation
    prof = profiling.profile_clusters(df)
    names = profiling.name_segments(prof)
    df["segment"] = df["cluster"].map(names)
    prof.insert(0, "segment", prof.index.map(names))
    prof["description"] = [
        profiling.describe_segment(row, prof) for _, row in prof.iterrows()
    ]
    prof.to_csv(config.PROFILE_FILE)

    # 2D projection for dashboards
    coords, pca = clustering.pca_projection(X)
    df["pca_1"], df["pca_2"] = coords[:, 0], coords[:, 1]

    df.to_csv(config.SEGMENTED_FILE, index=False)

    # Persist models and metrics
    joblib.dump(
        {"kmeans": km, "scaler": scaler, "features": feature_names, "names": names},
        config.MODELS_DIR / "kmeans_model.joblib",
    )
    row = k_table[k_table["k"] == k].iloc[0]
    metrics = {
        "n_clients": int(len(df)),
        "n_clusters": int(k),
        "silhouette_kmeans": float(row["silhouette_kmeans"]),
        "silhouette_hierarchical": float(row["silhouette_hierarchical"]),
        "davies_bouldin": float(row["davies_bouldin"]),
        "calinski_harabasz": float(row["calinski_harabasz"]),
        "ari_kmeans_vs_hierarchical": float(row["ari_kmeans_vs_hierarchical"]),
        "best_k_by_silhouette": int(k_table.loc[k_table["silhouette_kmeans"].idxmax(), "k"]),
        "pca_explained_variance": [float(v) for v in pca.explained_variance_ratio_],
        "segment_names": {str(cid): n for cid, n in names.items()},
    }
    config.METRICS_FILE.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(prof.drop(columns="description").T.to_string())


if __name__ == "__main__":
    main()
