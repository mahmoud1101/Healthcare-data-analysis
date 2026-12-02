# Healthcare Data Analysis and Prediction

## Overview

This project demonstrates a complete, reproducible machine-learning workflow on the public Wisconsin Diagnostic Breast Cancer dataset bundled with scikit-learn. The dataset contains anonymized numeric measurements of cell nuclei and a diagnosis target with benign and malignant classes.

## Objectives

- Load and inspect a real public healthcare-related dataset
- Explore the class distribution
- Prepare the data for modelling
- Train a logistic-regression classifier
- Evaluate the model with accuracy, a confusion matrix, and a classification report
- Communicate limitations responsibly

## Tools

Python, pandas, Matplotlib, and scikit-learn.

## Run the analysis

```bash
pip install -r requirements.txt
python src/analyze.py
```

The script creates:

- `images/diagnosis_distribution.png`
- `images/confusion_matrix.png`
- `results/model_results.md`

## Ethics and limitations

This is an educational machine-learning project, not a medical diagnostic tool. The results must not be used for clinical decisions. The dataset is public and anonymized, and no personal patient information is included.

## Results

The Logistic Regression model achieved:

- Accuracy: **98.2%**
- Test-set observations: **114**
- Total observations: **569**
- Features: **30**

### Visualizations

![Diagnosis distribution](diagnosis_distribution.png)

![Confusion matrix](confusion_matrix.png)

See the full classification report in [model_results.md](model_results.md).
