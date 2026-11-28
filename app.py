"""Streamlit web application for Student Performance Prediction."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"

st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓", layout="wide")

# Hide Streamlit default UI elements
st.markdown("""
    <style>
        #MainMenu {visibility: hidden;}
        header {visibility: hidden;}
        footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)
st.title("🎓 Student Performance Prediction")
st.write("Predict a student's **Final Score** and **Pass/Fail Status** using Machine Learning.")


@st.cache_resource
def load_models():
    reg = joblib.load(MODELS_DIR / "best_regressor.joblib")
    clf = joblib.load(MODELS_DIR / "best_classifier.joblib")
    return reg, clf


regressor, classifier = load_models()

col1, col2 = st.columns(2)
with col1:
    hours_studied = st.slider("Hours Studied (per day)", 0.5, 12.0, 6.0, 0.5)
    attendance = st.slider("Attendance Percentage (%)", 40.0, 100.0, 85.0, 1.0)
    previous_score = st.slider("Previous Exam Score", 25.0, 100.0, 72.0, 1.0)
    sleep_hours = st.slider("Sleep Hours (per day)", 4.0, 10.0, 7.5, 0.5)

with col2:
    assignments_completed = st.slider("Assignments Completed (out of 10)", 0, 10, 8)
    extracurricular = st.selectbox("Extracurricular Activities", ["Yes", "No"])
    internet_access = st.selectbox("Internet Access at Home", ["Yes", "No"])
    parental_education = st.selectbox("Parental Education Level", ["High School", "Bachelor", "Master"])

if st.button("Predict Performance", type="primary"):
    input_df = pd.DataFrame(
        [
            {
                "Hours_Studied": hours_studied,
                "Attendance_Percentage": attendance,
                "Previous_Score": previous_score,
                "Sleep_Hours": sleep_hours,
                "Assignments_Completed": assignments_completed,
                "Extracurricular_Activities": extracurricular,
                "Internet_Access": internet_access,
                "Parental_Education": parental_education,
            }
        ]
    )

    score = float(regressor.predict(input_df)[0])
    score = max(0.0, min(100.0, round(score, 2)))
    status = str(classifier.predict(input_df)[0])
    pass_idx = list(classifier.classes_).index("Pass")
    pass_prob = float(classifier.predict_proba(input_df)[0][pass_idx]) * 100

    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Final Score", f"{score} / 100")
    m2.metric("Predicted Status", status)
    m3.metric("Pass Probability", f"{pass_prob:.1f}%")


