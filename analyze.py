"""Healthcare data analysis and prediction project.

Uses the public Wisconsin Diagnostic Breast Cancer dataset bundled with
scikit-learn. The dataset is anonymized and contains numeric measurements of
cell nuclei; the target is diagnosis (malignant or benign).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
IMAGES = ROOT / "images"
RESULTS.mkdir(exist_ok=True)
IMAGES.mkdir(exist_ok=True)


def main() -> None:
    dataset = load_breast_cancer(as_frame=True)
    data = dataset.frame.copy()
    data["diagnosis"] = data["target"].map({0: "malignant", 1: "benign"})

    X = data.drop(columns=["target", "diagnosis"])
    y = data["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
        ]
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)
    report = classification_report(
        y_test, predictions, target_names=dataset.target_names
    )

    # Class distribution chart.
    data["diagnosis"].value_counts().reindex(["benign", "malignant"]).plot(
        kind="bar", color=["#2a9d8f", "#e76f51"], title="Diagnosis Distribution"
    )
    plt.xlabel("Diagnosis")
    plt.ylabel("Number of observations")
    plt.tight_layout()
    plt.savefig(IMAGES / "diagnosis_distribution.png", dpi=160)
    plt.close()

    # Confusion matrix chart.
    plt.imshow(matrix, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xticks([0, 1], dataset.target_names)
    plt.yticks([0, 1], dataset.target_names)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            plt.text(col, row, matrix[row, col], ha="center", va="center")
    plt.tight_layout()
    plt.savefig(IMAGES / "confusion_matrix.png", dpi=160)
    plt.close()

    metrics = f"""# Model Results

## Dataset

- Source: Wisconsin Diagnostic Breast Cancer dataset bundled with scikit-learn
- Observations: {len(data)}
- Features: {X.shape[1]}
- Target classes: benign and malignant
- Test-set size: {len(y_test)} observations

## Model

- StandardScaler
- LogisticRegression
- Stratified 80/20 train-test split
- Random state: 42

## Accuracy

**{accuracy:.3f}**

## Classification Report

```text
{report}
```

## Important limitation

This educational project is not a medical diagnostic tool. The results demonstrate a machine-learning workflow and must not be used for clinical decisions.
"""
    (RESULTS / "model_results.md").write_text(metrics, encoding="utf-8")
    print(metrics)


if __name__ == "__main__":
    main()
