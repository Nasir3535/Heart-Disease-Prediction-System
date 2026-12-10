"""Beginner-friendly Streamlit interface for the heart disease model."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "heart_model.pkl"
FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️")
st.title("❤️ Heart Disease Prediction")
st.write("Enter the patient information below to get a model estimate.")
if not MODEL_PATH.exists():
    st.warning("The model file is not ready yet. Run `python train_model.py` first.")
    st.stop()

model = joblib.load(MODEL_PATH)

with st.form("patient_information"):
    st.subheader("Patient information")
    left, right = st.columns(2)

    with left:
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=50)
        sex_label = st.selectbox("Sex", ["Female", "Male"])
        cp_label = st.selectbox(
            "Chest pain type", [
                "Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"
            ]
        )
        trestbps = st.number_input(
            "Resting blood pressure (mm Hg)", min_value=50, max_value=250, value=120
        )
        chol = st.number_input(
            "Cholesterol (mg/dl)", min_value=50, max_value=700, value=200
        )
        fbs_label = st.selectbox(
            "Fasting blood sugar above 120 mg/dl?", ["No", "Yes"]
        )
        restecg_label = st.selectbox(
            "Resting ECG", ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"]
        )

    with right:
        thalach = st.number_input(
            "Maximum heart rate", min_value=40, max_value=250, value=150
        )
        exang_label = st.selectbox("Exercise-induced angina?", ["No", "Yes"])
        oldpeak = st.number_input(
            "Oldpeak (ST depression)", min_value=0.0, max_value=10.0,
            value=1.0, step=0.1
        )
        slope_label = st.selectbox(
            "Slope of peak exercise ST segment", ["Upsloping", "Flat", "Downsloping"]
        )
        st.caption("The dataset also uses ca and thal; these are set to 0 and 2 for this simple form.")

    submitted = st.form_submit_button("Predict")

if submitted:
    cp_values = {
        "Typical angina": 0,
        "Atypical angina": 1,
        "Non-anginal pain": 2,
        "Asymptomatic": 3,
    }
    ecg_values = {
        "Normal": 0,
        "ST-T wave abnormality": 1,
        "Left ventricular hypertrophy": 2,
    }
    slope_values = {"Upsloping": 0, "Flat": 1, "Downsloping": 2}
    patient = pd.DataFrame([{
        "age": age,
        "sex": int(sex_label == "Male"),
        "cp": cp_values[cp_label],
        "trestbps": trestbps,
        "chol": chol,
        "fbs": int(fbs_label == "Yes"),
        "restecg": ecg_values[restecg_label],
        "thalach": thalach,
        "exang": int(exang_label == "Yes"),
        "oldpeak": oldpeak,
        "slope": slope_values[slope_label],
        "ca": 0,
        "thal": 2,
    }], columns=FEATURES)

    prediction = int(model.predict(patient)[0])
    probabilities = model.predict_proba(patient)[0]
    positive_probability = float(probabilities[list(model.classes_).index(1)])
    st.subheader("Prediction")
    if prediction == 1:
        st.error("Heart Disease Detected")
    else:
        st.success("No Heart Disease Detected")
    st.metric("Model probability for heart disease", f"{positive_probability:.1%}")
    st.caption("This probability reflects the model output, not a person's clinical risk.")


