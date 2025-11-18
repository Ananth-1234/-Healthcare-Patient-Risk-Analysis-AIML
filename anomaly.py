# anomaly.py
import pandas as pd
from pathlib import Path

ARTIFACTS = Path("artifacts")
ARTIFACTS.mkdir(parents=True, exist_ok=True)

# Load and preprocess data
def load_clean(csv_file=None):
    if csv_file is None:
        csv_file = Path(r"D:\task 1\healthcare_project\data\healthcare.csv")
    
    if not Path(csv_file).exists():
        raise FileNotFoundError(f"CSV not found at {csv_file}")
    
    df = pd.read_csv(csv_file, parse_dates=['Date of Admission','Discharge Date'], dayfirst=False)
    
    # Drop rows with missing dates
    df.dropna(subset=['Date of Admission','Discharge Date'], inplace=True)
    
    # Calculate Length of Stay
    df['Length_of_stay'] = (df['Discharge Date'] - df['Date of Admission']).dt.days
    return df

# Detect anomalies (example: stays longer than 30 days or very high Billing Amount)
def detect_anomalies(df):
    anomalies = pd.DataFrame()
    if 'Length_of_stay' in df.columns:
        anomalies = df[df['Length_of_stay'] > 30]
    if 'Billing Amount' in df.columns:
        anomalies_billing = df[df['Billing Amount'] > df['Billing Amount'].quantile(0.99)]
        anomalies = pd.concat([anomalies, anomalies_billing]).drop_duplicates()
    return anomalies

# Run anomaly detection
def run_anomaly(csv_file=None):
    df = load_clean(csv_file)
    anomalies = detect_anomalies(df)
    # Save to CSV
    out_path = ARTIFACTS / "anomalies_combined.csv"
    anomalies.to_csv(out_path, index=False)
    print(f"Total anomalies found: {len(anomalies)}. Saved to {out_path}")
    return anomalies

# Test run
if __name__ == "__main__":
    anoms = run_anomaly()
    print(anoms.head())
