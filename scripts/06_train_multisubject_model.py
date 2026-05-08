from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


FEATURES_PATH = "results/all_subjects_features.csv"

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

LABEL_ORDER = ["Wake", "N1", "N2", "N3", "REM"]


def main():
    print("Loading multi-subject features...")
    df = pd.read_csv(FEATURES_PATH)

    print("Dataset shape:", df.shape)

    print("\nSubjects:")
    print(df["subject"].value_counts())

    print("\nLabel distribution:")
    print(df["label"].value_counts())

    # These columns are not used as model input features.
    # max_abs_uv is kept as a quality-control value, not as a training feature.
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

    # Subject-independent split:
    # the same subject cannot appear in both train and test.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.3,
        random_state=42,
    )

    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_subjects = sorted(df.iloc[train_idx]["subject"].unique())
    test_subjects = sorted(df.iloc[test_idx]["subject"].unique())

    print("\n===================================")
    print("SUBJECT-INDEPENDENT SPLIT")
    print("===================================")
    print("Train subjects:", train_subjects)
    print("Test subjects:", test_subjects)
    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)

    print("\nTrain label distribution:")
    print(y_train.value_counts())

    print("\nTest label distribution:")
    print(y_test.value_counts())

    models = {
        "SVM": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    SVC(
                        kernel="rbf",
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        ),
    }

    for model_name, model in models.items():
        print("\n===================================")
        print(f"Training model: {model_name}")
        print("===================================")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        report = classification_report(
            y_test,
            y_pred,
            labels=LABEL_ORDER,
            zero_division=0,
        )

        print(report)

        report_path = RESULTS_DIR / f"{model_name}_multisubject_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("SUBJECT-INDEPENDENT EVALUATION\n\n")
            f.write(f"Train subjects: {train_subjects}\n")
            f.write(f"Test subjects: {test_subjects}\n\n")
            f.write(report)

        cm = confusion_matrix(y_test, y_pred, labels=LABEL_ORDER)

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=LABEL_ORDER,
        )
        disp.plot(values_format="d")
        plt.title(f"{model_name} Multi-Subject Confusion Matrix")
        plt.tight_layout()

        cm_path = RESULTS_DIR / f"{model_name}_multisubject_confusion_matrix.png"
        plt.savefig(cm_path, dpi=300)
        plt.close()

        print("Saved report:", report_path)
        print("Saved confusion matrix:", cm_path)


if __name__ == "__main__":
    main()
    