---
title: Classification Portfolio
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: streamlit
app_file: app.py
pinned: false
---

# Machine Learning Classification Portfolio

This repository brings together three end-to-end classification projects built with Python and `scikit-learn`:

1. **Classification on Highly Imbalanced Data** (`Classification1-Classification on Highly Imbalanced Data`)
   - Explores class imbalance handling and supervised model evaluation on skewed tabular data.
   - Compares classifiers using stratified splits, `classification_report`, and `confusion_matrix`, and exports the selected model via `joblib`.

2. **Search Queries Anomaly Detection** (`Classification2 - Search Querries Anomaly Detection`)
   - Analyzes `Queries.csv` (`1,000` search query records), formats `CTR`, and uses `IsolationForest` to create a binary `is_anomaly` target (`908` normal, `92` anomalous).
   - Evaluates `LogisticRegression`, `DecisionTreeClassifier`, and `RandomForestClassifier` without SMOTE to avoid synthetic-sample overfitting risks, exporting `rf_anomaly_model.joblib`.

3. **MNIST Digits Classification** (`Classification3 -MNIST Digits Classification`)
   - Loads `mnist_784` (`70,000` samples, `784` pixel features, classes `0`–`9`) directly via `fetch_openml`, scales pixel intensities to `[0, 1]`, and applies a stratified `80/20` train-test split (`56,000` train / `14,000` test).
   - Benchmarks `LogisticRegression` (`0.92` accuracy), `DecisionTreeClassifier` (`0.87` accuracy), and `RandomForestClassifier` (`0.97` accuracy) without SMOTE, evaluates confusion matrices and sample predictions, and exports `rf_mnist_model.joblib`.

## Repository Structure

```text
Classification/
├── README.md
├── requirements.txt
├── app.py
├── Classification1-Classification on Highly Imbalanced Data/
├── Classification2 - Search Querries Anomaly Detection/
└── Classification3 -MNIST Digits Classification/
```

## Setup & Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the interactive demo app (for Hugging Face Spaces or local preview):
   ```bash
   streamlit run app.py
   ```
