import streamlit as st
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import pickle

@st.cache_data
def load_data_and_model():
    with open('../../data/processed/transformed_X.pkl', 'rb') as f:
        X = pickle.load(f)
    with open('../../data/processed/y.pkl', 'rb') as f:
        y = pickle.load(f)
    with open('../../results/model_applied.pkl', 'rb') as f:
        model = pickle.load(f)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_test, y_test, model

# Load data and model
X_test, y_test, model = load_data_and_model()

# Title
st.title("Network Intrusion Detection Dashboard (CIC-IDS2017)")

# Metrics
y_pred = model.predict(X_test)
metrics = {
    'Accuracy': np.mean(y_pred == y_test),
    'Precision': np.sum((y_pred == 1) & (y_test == 1)) / np.sum(y_pred == 1) if np.sum(y_pred == 1) > 0 else 0,
    'Recall': np.sum((y_pred == 1) & (y_test == 1)) / np.sum(y_test == 1) if np.sum(y_test == 1) > 0 else 0
}
st.subheader("Model Metrics")
st.write(pd.DataFrame(metrics, index=[0]))

# Prediction Input
st.subheader("Predict New Data")
input_data = st.text_input("Enter 10 feature values (comma-separated, e.g., 1000,10,5,500,...):")
if st.button("Predict"):
    if input_data:
        try:
            features = np.array([float(x) for x in input_data.split(',')][:10]).reshape(1, -1)  # Limit to 10
            prediction = model.predict(features)
            st.write(f"Prediction: {'Attack' if prediction[0] == 1 else 'Normal'}")
        except Exception as e:
            st.error(f"Error: {e}")

# Download Predictions
if st.button("Download Predictions"):
    predictions_df = pd.DataFrame({'Predicted': y_pred, 'Actual': y_test})
    csv = predictions_df.to_csv(index=False)
    st.download_button(label="Download CSV", data=csv, file_name='predictions.csv', mime='text/csv')