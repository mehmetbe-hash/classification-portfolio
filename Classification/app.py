from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Classification Portfolio", layout="centered")

BASE_DIR = Path(__file__).resolve().parent
MNIST_MODEL_PATH = BASE_DIR / "Classification3 -MNIST Digits Classification" / "rf_mnist_model.joblib"
ANOMALY_MODEL_PATH = BASE_DIR / "Classification2 - Search Querries Anomaly Detection" / "rf_anomaly_model.joblib"


@st.cache_resource
def load_mnist_model():
    if MNIST_MODEL_PATH.exists():
        return joblib.load(MNIST_MODEL_PATH)
    data = fetch_openml("mnist_784", version=1, as_frame=True)
    x_scaled = data["data"] / 255.0
    y_int = data["target"].astype(int)
    x_train, _, y_train, _ = train_test_split(
        x_scaled, y_int, test_size=0.2, random_state=42, stratify=y_int
    )
    rf_fallback = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    rf_fallback.fit(x_train, y_train)
    return rf_fallback


@st.cache_resource
def load_anomaly_model():
    if ANOMALY_MODEL_PATH.exists():
        return joblib.load(ANOMALY_MODEL_PATH)
    return None


mnist_model = load_mnist_model()
anomaly_model = load_anomaly_model()

st.title("Classification Portfolio")
st.write("Interactive Streamlit app for the 3 classification projects in this portfolio.")

project = st.selectbox(
    "Select a Project",
    [
        "1. Classification on Highly Imbalanced Data",
        "2. Search Queries Anomaly Detection",
        "3. MNIST Digits Classification",
    ],
)

if project == "1. Classification on Highly Imbalanced Data":
    st.subheader("Classification on Highly Imbalanced Data")
    st.write("Completed notebook with imbalanced class handling, model benchmarking, evaluation metrics, and saved model.")

elif project == "2. Search Queries Anomaly Detection":
    st.subheader("Search Queries Anomaly Detection")
    clicks = st.number_input("Clicks", min_value=0.0, value=500.0)
    impressions = st.number_input("Impressions", min_value=0.0, value=10000.0)
    ctr_pct = st.number_input("CTR (%)", min_value=0.0, value=5.0)
    position = st.number_input("Position", min_value=0.0, value=3.5)

    if st.button("Predict Anomaly"):
        if anomaly_model is None:
            st.warning("rf_anomaly_model.joblib not found.")
        else:
            row = pd.DataFrame(
                [[float(clicks), float(impressions), float(ctr_pct) / 100.0, float(position)]],
                columns=["Clicks", "Impressions", "CTR", "Position"],
            )
            if hasattr(anomaly_model, "feature_names_in_"):
                row = row.reindex(columns=anomaly_model.feature_names_in_, fill_value=0.0)
            pred = int(anomaly_model.predict(row)[0])
            st.success("Anomaly (1)" if pred == 1 else "Normal (0)")

elif project == "3. MNIST Digits Classification":
    st.subheader("MNIST Digits Classification (0-9)")
    st.write("Select a test sample index (0 to 13999) to preview the 28x28 digit and predict with Random Forest.")
    sample_idx = st.slider("Test Sample Index", min_value=0, max_value=13999, value=0)

    if st.button("Predict Digit"):
        data = fetch_openml("mnist_784", version=1, as_frame=True)
        x_scaled = data["data"] / 255.0
        y_int = data["target"].astype(int)
        _, x_test, _, y_test = train_test_split(
            x_scaled, y_int, test_size=0.2, random_state=42, stratify=y_int
        )
        sample_row = x_test.iloc[[sample_idx]]
        img = np.array(sample_row.iloc[0]).reshape(28, 28)
        st.image(img, caption=f"Actual Label: {y_test.iloc[sample_idx]}", width=180)
        pred_digit = int(mnist_model.predict(sample_row)[0])
        st.success(f"Predicted Digit: {pred_digit}")