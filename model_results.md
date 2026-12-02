# Model Results

## Dataset

- Source: Wisconsin Diagnostic Breast Cancer dataset bundled with scikit-learn
- Observations: 569
- Features: 30
- Target classes: benign and malignant
- Test-set size: 114 observations

## Model

- StandardScaler
- LogisticRegression
- Stratified 80/20 train-test split
- Random state: 42

## Accuracy

**0.982**

## Classification Report

```text
              precision    recall  f1-score   support

   malignant       0.98      0.98      0.98        42
      benign       0.99      0.99      0.99        72

    accuracy                           0.98       114
   macro avg       0.98      0.98      0.98       114
weighted avg       0.98      0.98      0.98       114

```

## Important limitation

This educational project is not a medical diagnostic tool. The results demonstrate a machine-learning workflow and must not be used for clinical decisions.
