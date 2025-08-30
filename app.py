# app/app.py
import os
import json
import joblib
import pandas as pd
import streamlit as st

# Paths
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL_PATH = os.path.join(ROOT, "model", "disease_model.joblib")
META_PATH = os.path.join(ROOT, "model", "metadata.json")

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta

def red_flag_check(row):
    # Simple triage hints (NOT medical advice)
    alerts = []
    if row.get("chest_pain", 0) == 1 and row.get("shortness_of_breath", 0) == 1:
        alerts.append("Chest pain + shortness of breath can be serious. Please seek urgent medical care.")
    if row.get("fever", 0) == 1 and row.get("temperature_c", 36.0) >= 39.0:
        alerts.append("High fever detected. Consider consulting a doctor.")
    return alerts

def main():
    st.set_page_config(page_title="Healthcare Assistant (Demo)", page_icon="🩺", layout="centered")
    st.title("🩺 Healthcare Assistant (Demo)")
    st.caption("Educational project. Not for clinical use. Always consult a qualified medical professional.")

    model, meta = load_artifacts()
    categorical_cols = meta["categorical_cols"]
    numeric_cols = meta["numeric_cols"]
    symptom_cols = meta["symptom_cols"]
    all_cols = categorical_cols + numeric_cols + symptom_cols

    st.subheader("Enter Patient Details")
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=0, max_value=120, value=30, step=1)
        gender = st.selectbox("Gender", ["F", "M", "Other"], index=0)
        temperature_c = st.number_input("Temperature (°C)", min_value=30.0, max_value=45.0, value=37.5, step=0.1)
    with col2:
        heart_rate = st.number_input("Heart Rate (bpm)", min_value=30, max_value=220, value=80, step=1)
        bp_sys = st.number_input("Systolic BP (mmHg)", min_value=80, max_value=220, value=120, step=1)

    st.subheader("Symptoms & Risk Factors")
    # Group some common symptoms together for UI
    left, right = st.columns(2)
    common_symptoms = ["cough", "fever", "sore_throat", "fatigue", "headache", "shortness_of_breath", "chest_pain"]
    other_symptoms = ["nausea", "diarrhea", "loss_of_smell", "itchy_eyes", "joint_pain", "rash"]
    risks = ["travel_recent", "smoker", "diabetic"]

    selections = {}

    with left:
        st.markdown("**Common symptoms**")
        for s in common_symptoms:
            selections[s] = st.checkbox(s.replace("_"," ").title(), value=False)

    with right:
        st.markdown("**Other symptoms**")
        for s in other_symptoms:
            selections[s] = st.checkbox(s.replace("_"," ").title(), value=False)
        st.markdown("**Risk factors**")
        for s in risks:
            selections[s] = st.checkbox(s.replace("_"," ").title(), value=False)

    if st.button("Predict Disease"):
        # Build a single-row DataFrame in the SAME column order as training
        row = {
            "gender": gender,
            "age": age,
            "temperature_c": float(temperature_c),
            "heart_rate": int(heart_rate),
            "bp_sys": int(bp_sys),
        }
        for c in symptom_cols:
            row[c] = int(selections.get(c, 0))

        X = pd.DataFrame([row], columns=categorical_cols + numeric_cols + symptom_cols)

        # Predictions
        proba = None
        try:
            proba = model.predict_proba(X)[0]
            classes = model.classes_
            top = sorted(zip(classes, proba), key=lambda x: x[1], reverse=True)[:3]
            st.subheader("Top Predictions")
            for disease, p in top:
                st.write(f"- **{disease}** — Probability: {p:.2%}")
        except Exception as e:
            st.error(f"Prediction failed: {e}")

        alerts = red_flag_check(row)
        if alerts:
            st.warning(" | ".join(alerts))

        with st.expander("What did I enter?"):
            st.json(row)

    st.divider()
    st.caption(
        "Disclaimer: This demo is for learning purposes only and must not be used to make medical decisions. "
        "If you feel unwell or have urgent symptoms, seek professional care immediately."
    )

if __name__ == "__main__":
    main()
