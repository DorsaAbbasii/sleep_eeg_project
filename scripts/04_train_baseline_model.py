from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


FEATURES_PATH = "results/sc4001_features.csv"

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def main():
    print("Loading features...")
    df = pd.read_csv(FEATURES_PATH)

    print("Dataset shape:", df.shape)
    print("\nLabel distribution:")
    print(df["label"].value_counts())

    # Columns that are not model features
    non_feature_cols = ["subject", "epoch", "start_time_sec", "label"]

    X = df.drop(columns=non_feature_cols)
    y = df["label"]

    # This random split is only for testing the pipeline on one subject.
    # For final thesis, use subject-level split with many subjects.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    print("\nTrain size:", X_train.shape)
    print("Test size:", X_test.shape)

    models = {
        "SVM": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", SVC(kernel="rbf", class_weight="balanced", random_state=42)),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
        ),
    }

    for model_name, model in models.items():
        print("\n===================================")
        print(f"Training model: {model_name}")
        print("===================================")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        report = classification_report(y_test, y_pred)
        print(report)

        # Save classification report
        report_path = RESULTS_DIR / f"{model_name}_classification_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)

        # Confusion matrix
        labels = ["Wake", "N1", "N2", "N3", "REM"]
        cm = confusion_matrix(y_test, y_pred, labels=labels)

        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
        disp.plot(values_format="d")
        plt.title(f"{model_name} Confusion Matrix")
        plt.tight_layout()

        cm_path = RESULTS_DIR / f"{model_name}_confusion_matrix.png"
        plt.savefig(cm_path, dpi=300)
        plt.close()

        print("Saved report:", report_path)
        print("Saved confusion matrix:", cm_path)


if __name__ == "__main__":
    main()
    