# model.py
# Run: py model.py
import os
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Paths
DATA_PATH = Path("data/healthcare.csv")
MODEL_PATH = Path("models/rf_pipeline.joblib")
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

# Load CSV data
def load_data(path=DATA_PATH):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Put your dataset at {path}")
    try:
        df = pd.read_csv(path, parse_dates=['Date of Admission','Discharge Date'], dayfirst=False)
    except Exception:
        df = pd.read_csv(path)
    return df

# Preprocessing
def preprocess(df):
    # Convert Billing Amount to numeric
    if 'Billing Amount' in df.columns:
        df['Billing Amount'] = (
            df['Billing Amount'].astype(str)
            .str.replace('[^\d\.\-]', '', regex=True)
            .replace('', np.nan)
            .astype(float)
        )
    # Convert Age to numeric
    if 'Age' in df.columns:
        df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
    # Calculate Length of Stay
    if 'Date of Admission' in df.columns and 'Discharge Date' in df.columns:
        df['Length_of_stay'] = (
            pd.to_datetime(df['Discharge Date'], errors='coerce') -
            pd.to_datetime(df['Date of Admission'], errors='coerce')
        ).dt.days
        df['Length_of_stay'] = df['Length_of_stay'].fillna(0)
    else:
        df['Length_of_stay'] = 0
    return df

# Select features
def select_features(df):
    preferred = [
        'Age','Gender','Blood Type','Medical Condition','Doctor','Hospital',
        'Insurance Provider','Billing Amount','Admission Type','Medication','Length_of_stay'
    ]
    features = [c for c in preferred if c in df.columns]
    return features

# Train pipeline
def train_pipeline(df, save_path=MODEL_PATH, test_size=0.2, random_state=42):
    # Drop rows without target
    df = df.dropna(subset=['Test Results']).copy()
    df = preprocess(df)
    features = select_features(df)
    if len(features) == 0:
        raise ValueError("No features found in dataset. Check column names.")
    
    X = df[features]
    y = df['Test Results'].astype(str)

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # Identify numeric and categorical features
    num_features = [c for c in features if pd.api.types.is_numeric_dtype(X_train[c])]
    cat_features = [c for c in features if c not in num_features]

    # Pipelines
    num_pipeline = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ('impute', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))  # updated
    ])

    preprocessor = ColumnTransformer([
        ('num', num_pipeline, num_features),
        ('cat', cat_pipeline, cat_features)
    ], sparse_threshold=0)

    pipeline = Pipeline([
        ('preproc', preprocessor),
        ('clf', RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1))
    ])

    # Train
    pipeline.fit(X_train, y_train)

    # Predictions and evaluation
    y_pred = pipeline.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Classification report:\n", classification_report(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred, labels=sorted(y.unique()))
    print("Confusion matrix:\n", cm)

    # Save pipeline
    joblib.dump({'pipeline': pipeline, 'features': features}, save_path)
    print("Saved pipeline to", save_path)
    return pipeline, features

# Main
if __name__ == "__main__":
    df = load_data()
    pipeline, features = train_pipeline(df)
