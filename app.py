# app.py
import streamlit as st
from pathlib import Path
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

import eda as eda_module
import model as model_module
import anomaly as anomaly_module
import ai_doctor as ai_module

# Streamlit page setup
st.set_page_config(layout="wide", page_title="Healthcare ML Dashboard")
st.title("Healthcare Project — EDA, Modeling, Anomalies, AI Doctor Recommendation")

# Default paths
DATA_DEFAULT = Path(r"D:\task 1\healthcare_project\data\healthcare.csv")
MODEL_PATH = Path("models/rf_pipeline.joblib")
ARTIFACTS = Path("artifacts")
ARTIFACTS.mkdir(exist_ok=True, parents=True)

# File uploader
uploaded = st.file_uploader("Upload healthcare CSV (optional)", type=["csv"])

@st.cache_data
def load_df(uploaded_file=None):
    csv_file = uploaded_file if uploaded_file is not None else DATA_DEFAULT
    if not Path(csv_file).exists():
        st.error(f"CSV file not found at {csv_file}. Please upload your CSV.")
        return None

    df = pd.read_csv(csv_file, parse_dates=['Date of Admission','Discharge Date'], dayfirst=False)
    df.dropna(subset=['Date of Admission','Discharge Date'], inplace=True)
    df['Length_of_stay'] = (df['Discharge Date'] - df['Date of Admission']).dt.days
    return df

# Load dataframe
df = load_df(uploaded)
if df is None:
    st.stop()

# Sidebar: Quick actions
st.sidebar.header("Quick actions")

if st.sidebar.button("Run EDA (save figures)"):
    with st.spinner("Running EDA..."):
        eda_module.run_eda()
    st.success("EDA complete. Figures saved to artifacts/.")

if st.sidebar.button("Run anomaly detection (save CSV)"):
    with st.spinner("Running anomaly detection..."):
        anomalies = anomaly_module.run_anomaly(uploaded)
    st.success("Anomaly detection complete. See artifacts/anomalies_combined.csv")
    st.dataframe(anomalies.head(10))

# Main page: Data preview
st.markdown("## Data preview")
st.write("Rows:", df.shape[0], "Columns:", df.shape[1])
st.dataframe(df.head(10))

# Quick EDA plots
st.markdown("## Quick EDA plots (inline)")
if 'Age' in df.columns:
    fig, ax = plt.subplots()
    sns.histplot(df['Age'].dropna(), bins=30, kde=True, ax=ax)
    ax.set_title("Age distribution")
    st.pyplot(fig)

if 'Billing Amount' in df.columns:
    df['Billing Amount_clean'] = (
        df['Billing Amount'].astype(str)
        .str.replace(r'[^\d\.\-]', '', regex=True)
        .replace('', pd.NA)
        .astype(float)
    )
    fig, ax = plt.subplots()
    sns.histplot(df['Billing Amount_clean'].dropna(), bins=50, kde=True, ax=ax)
    ax.set_title("Billing Amount distribution")
    st.pyplot(fig)

# Anomaly detection quick
st.markdown("## Anomaly detection (quick)")
anoms = anomaly_module.run_anomaly(uploaded)
st.write("Anomalies detected:", len(anoms))
st.dataframe(anoms.head(10))

# Modeling section
st.markdown("## Modeling")
col1, col2 = st.columns(2)

with col1:
    st.write("Model file:")
    st.write(str(MODEL_PATH))
    if MODEL_PATH.exists():
        st.success("Model pipeline found. You can load and run predictions.")
    else:
        st.info("No saved model. It will be trained if you click the button below.")

with col2:
    if st.button("Train model now"):
        with st.spinner("Training model..."):
            pipeline, features = model_module.train_pipeline(df)
        st.success("Model trained and saved.")
        st.write("Features used:", features)

# Load model
if MODEL_PATH.exists():
    data = joblib.load(MODEL_PATH)
    pipeline = data['pipeline']
    features = data['features']

    st.markdown("### Make predictions (sample)")
    missing = [c for c in features if c not in df.columns]
    if missing:
        st.warning("Model expects missing features: " + ", ".join(missing))
    else:
        sample = df[features].iloc[:10].copy()
        if 'Length_of_stay' in features and 'Length_of_stay' not in sample.columns:
            sample['Length_of_stay'] = (pd.to_datetime(sample['Discharge Date'], errors='coerce') -
                                        pd.to_datetime(sample['Date of Admission'], errors='coerce')).dt.days.fillna(0)
        preds = pipeline.predict(sample)
        sample_out = sample.reset_index(drop=True)
        sample_out['predicted_test_result'] = preds
        st.dataframe(sample_out.head(10))

# AI Doctor Recommendation
st.markdown("## AI Doctor Recommendation (sample)")
if st.button("Show recommendation for first row"):
    first = df.iloc[0]
    age = first.get('Age', 'N/A')
    cond = first.get('Medical Condition', 'N/A')
    meds = first.get('Medication', 'N/A')
    pred_text = "N/A"

    if MODEL_PATH.exists() and features:
        sample = pd.DataFrame([first[features]])
        try:
            pred_text = str(pipeline.predict(sample)[0])
        except Exception:
            pred_text = "predict failed"

    rec, actions = ai_module.generate_recommendation(age, cond, meds, pred_text)
    st.write(rec)
    st.write("Actionable advice:")
    for a in actions:
        st.write("-", a)

# Notes
st.markdown("### Notes")
st.write("- Make sure 'data/healthcare.csv' exists or upload a file.")
st.write("- Remove PII (Name, ID) before sharing publicly.")
st.write("- This tool is for demonstration; AI suggestions are not medical advice.")
