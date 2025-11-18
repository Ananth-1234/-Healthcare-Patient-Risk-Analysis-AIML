# eda.py
# Run: py eda.py
import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

sns.set(style="whitegrid")

DATA_PATH = Path("data/healthcare.csv")
OUT_DIR = Path("artifacts")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def safe_read(path):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Please place your dataset at {path}")
    # Try parse dates if available
    try:
        return pd.read_csv(path, parse_dates=['Date of Admission','Discharge Date'], dayfirst=False)
    except Exception:
        return pd.read_csv(path)

def clean_numeric(df):
    # clean Billing Amount and Age
    if 'Billing Amount' in df.columns:
        df['Billing Amount'] = (df['Billing Amount'].astype(str)
                                .str.replace('[^\d\.\-]', '', regex=True)
                                .replace('', np.nan).astype(float))
    if 'Age' in df.columns:
        df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
    return df

def plot_hist(series, title, fname, bins=30, kde=True):
    plt.figure(figsize=(8,4))
    sns.histplot(series.dropna(), bins=bins, kde=kde)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(OUT_DIR / fname)
    plt.close()

def bar_counts(series, title, fname, top=25):
    vc = series.fillna("missing").value_counts().nlargest(top)
    plt.figure(figsize=(10,6))
    sns.barplot(x=vc.values, y=vc.index)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(OUT_DIR / fname)
    plt.close()

def run_eda():
    df = safe_read(DATA_PATH)
    df = clean_numeric(df)
    print("Data shape:", df.shape)
    df.info()

    # Age
    if 'Age' in df.columns:
        plot_hist(df['Age'], "Age distribution", "age_dist.png", bins=40)

    # Billing Amount
    if 'Billing Amount' in df.columns:
        plot_hist(df['Billing Amount'], "Billing Amount distribution", "billing_dist.png", bins=60, kde=True)
        # Log view for billing
        df['billing_log'] = np.log1p(df['Billing Amount'].fillna(0))
        plot_hist(df['billing_log'], "Log(Billing Amount+1) distribution", "billing_log_dist.png", bins=60, kde=True)

    # Room Number
    if 'Room Number' in df.columns:
        try:
            if pd.api.types.is_numeric_dtype(df['Room Number']):
                plot_hist(df['Room Number'].dropna().astype(int), "Room Number distribution", "room_dist.png", bins=50, kde=False)
            else:
                bar_counts(df['Room Number'], "Top Room Numbers", "room_top.png", top=30)
        except Exception:
            bar_counts(df['Room Number'].astype(str), "Top Room Numbers", "room_top.png", top=30)

    # Frequency plots
    for col in ['Medical Condition','Admission Type','Medication']:
        if col in df.columns:
            bar_counts(df[col], f"Top values for {col}", f"{col.replace(' ','_')}_top.png", top=30)

    # Save a head and summary
    df.head(50).to_csv(OUT_DIR / "df_head.csv", index=False)
    df.describe(include='all').to_csv(OUT_DIR / "df_summary.csv")
    print("EDA artifacts saved in", OUT_DIR.resolve())

if __name__ == "__main__":
    run_eda()
