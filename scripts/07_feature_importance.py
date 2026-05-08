from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier


FEATURES_PATH = "results/all_subjects_features.csv"

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def main():
    print("Loading multi-subject features...")
    df = pd.read_csv(FEATURES_PATH)

    print("Dataset shape:", df.shape)

    non_feature_cols = [
        "subject",
        "epoch",
        "start_time_sec",
        "label",
        "max_abs_uv",
    ]

    X = df.drop(columns=non_feature_cols)
    y = df["label"]
    groups = df["subject"]

    print("\nNumber of features:", X.shape[1])
    print("Features:")
    for col in X.columns:
        print("-", col)

    # Same subject-independent split as before
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.3,
        random_state=42,
    )

    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    train_subjects = sorted(df.iloc[train_idx]["subject"].unique())
    test_subjects = sorted(df.iloc[test_idx]["subject"].unique())

    print("\nTrain subjects:", train_subjects)
    print("Test subjects:", test_subjects)

    print("\nTraining Random Forest...")
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    importances = model.feature_importances_

    importance_df = pd.DataFrame(
        {
            "feature": X.columns,
            "importance": importances,
        }
    ).sort_values(by="importance", ascending=False)

    output_csv = RESULTS_DIR / "RandomForest_feature_importance.csv"
    importance_df.to_csv(output_csv, index=False)

    print("\n===================================")
    print("TOP 15 IMPORTANT FEATURES")
    print("===================================")
    print(importance_df.head(15))

    print("\nSaved feature importance table:")
    print(output_csv)

    # Plot top 15 features
    top_n = 15
    top_features = importance_df.head(top_n).sort_values(by="importance")

    plt.figure(figsize=(10, 7))
    plt.barh(top_features["feature"], top_features["importance"])
    plt.xlabel("Feature importance")
    plt.ylabel("EEG feature")
    plt.title("Top 15 Random Forest Feature Importances")
    plt.tight_layout()

    output_plot = RESULTS_DIR / "RandomForest_feature_importance_top15.png"
    plt.savefig(output_plot, dpi=300)
    plt.close()

    print("\nSaved feature importance plot:")
    print(output_plot)

    # Optional: aggregate importance by frequency band
    band_keywords = ["delta", "theta", "alpha", "beta", "gamma"]

    band_rows = []
    for band in band_keywords:
        band_importance = importance_df[
            importance_df["feature"].str.contains(band, case=False)
        ]["importance"].sum()

        band_rows.append(
            {
                "band": band,
                "total_importance": band_importance,
            }
        )

    band_df = pd.DataFrame(band_rows).sort_values(
        by="total_importance",
        ascending=False,
    )

    output_band_csv = RESULTS_DIR / "RandomForest_band_importance.csv"
    band_df.to_csv(output_band_csv, index=False)

    print("\n===================================")
    print("IMPORTANCE BY FREQUENCY BAND")
    print("===================================")
    print(band_df)

    print("\nSaved band importance table:")
    print(output_band_csv)

    # Plot band importance
    band_plot_df = band_df.sort_values(by="total_importance")

    plt.figure(figsize=(8, 5))
    plt.barh(band_plot_df["band"], band_plot_df["total_importance"])
    plt.xlabel("Total feature importance")
    plt.ylabel("Frequency band")
    plt.title("Random Forest Importance by EEG Frequency Band")
    plt.tight_layout()

    output_band_plot = RESULTS_DIR / "RandomForest_band_importance.png"
    plt.savefig(output_band_plot, dpi=300)
    plt.close()

    print("\nSaved band importance plot:")
    print(output_band_plot)


if __name__ == "__main__":
    main()
