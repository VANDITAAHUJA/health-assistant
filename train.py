# src/train.py
"""
Train a simple disease prediction model from a tabular dataset.
This is for educational/demo purposes only — NOT for clinical use.
"""
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score
import joblib

# Paths
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_PATH = os.path.join(ROOT, "data", "sample_patients.csv")
MODEL_PATH = os.path.join(ROOT, "model", "disease_model.joblib")
META_PATH = os.path.join(ROOT, "model", "metadata.json")

def main():
    df = pd.read_csv(DATA_PATH)

    # Target
    y = df["disease"]
    X = df.drop(columns=["disease"])

    # Define columns by type
    categorical_cols = ["gender"]
    numeric_cols = ["age", "temperature_c", "heart_rate", "bp_sys"]
    # All remaining 0/1 symptom/risk columns are treated as numeric passthrough
    symptom_cols = [c for c in X.columns if c not in categorical_cols + numeric_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", StandardScaler(), numeric_cols),
            ("sym", "passthrough", symptom_cols),
        ]
    )

    # A simple but strong baseline
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    pipe = Pipeline(steps=[("prep", preprocessor), ("clf", clf)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    print("Accuracy:", round(acc, 3))
    print("F1 (weighted):", round(f1, 3))
    print("\nClassification report:\n", classification_report(y_test, y_pred))

    # Save the model (pipeline includes preprocessing)
    joblib.dump(pipe, MODEL_PATH)

    # Save metadata needed by the app
    metadata = {
        "categorical_cols": categorical_cols,
        "numeric_cols": numeric_cols,
        "symptom_cols": symptom_cols,
        "classes_": sorted(list(y.unique()))
    }
    import json, io
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved model to: {MODEL_PATH}")
    print(f"Saved metadata to: {META_PATH}")

if __name__ == "__main__":
    main()
