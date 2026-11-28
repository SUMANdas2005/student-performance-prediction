"""Streamlit web application for Student Academic Performance Prediction."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"

st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓", layout="wide")

st.markdown(
    """
    <style>
        #MainMenu {visibility: hidden;}
        header {visibility: hidden;}
        footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🎓 Student Academic Performance Prediction")
st.write("Predict a university student's **Final Exam Score** and **Pass/Fail Status**.")


@st.cache_resource
def load_models():
    reg = joblib.load(MODELS_DIR / "best_regressor.joblib")
    clf = joblib.load(MODELS_DIR / "best_classifier.joblib")
    return reg, clf


regressor, classifier = load_models()

col1, col2, col3 = st.columns(3)
with col1:
    branch = st.selectbox("Branch", ["CSE", "AI & ML", "Data Science", "ECE", "BCA"])
    year_of_study = st.selectbox("Year of Study", [1, 2, 3, 4], index=2)
    commute_mode = st.selectbox("Commute Mode", ["Hostel", "Bus", "Local Train", "Walk"])
    daily_study_hrs = st.slider("Daily Study Hours", 0.5, 10.0, 4.5, 0.5)
    class_attendance = st.slider("Class Attendance (%)", 35.0, 100.0, 82.0, 1.0)
    lab_participation = st.slider("Lab Participation (1-10)", 1.0, 10.0, 7.5, 0.5)

with col2:
    midterm_score = st.slider("Midterm Score", 15.0, 100.0, 68.0, 1.0)
    quiz_avg = st.slider("Quiz Average", 20.0, 100.0, 70.0, 1.0)
    assignment_score = st.slider("Assignment Score", 25.0, 100.0, 75.0, 1.0)
    coding_practice_hrs = st.slider("Coding Practice (hrs/week)", 0.0, 15.0, 5.5, 0.5)
    backlogs_count = st.selectbox("Previous Backlogs", [0, 1, 2, 3])
    sleep_duration = st.slider("Sleep Duration (hrs/day)", 4.0, 9.5, 7.0, 0.5)

with col3:
    screen_time_hrs = st.slider("Screen Time (hrs/day)", 1.0, 10.0, 4.0, 0.5)
    family_support = st.selectbox("Family Support", ["High", "Medium", "Low"])
    tuition_coaching = st.selectbox("Tuition / Coaching", ["No", "Yes"])
    extracurricular_club = st.selectbox("Extracurricular Club", ["Yes", "No"])
    internet_facility = st.selectbox("Internet Facility", ["Yes", "No"])

if st.button("Predict Performance", type="primary"):
    input_df = pd.DataFrame(
        [
            {
                "branch": branch,
                "year_of_study": year_of_study,
                "commute_mode": commute_mode,
                "daily_study_hrs": daily_study_hrs,
                "class_attendance": class_attendance,
                "lab_participation": lab_participation,
                "midterm_score": midterm_score,
                "quiz_avg": quiz_avg,
                "assignment_score": assignment_score,
                "coding_practice_hrs": coding_practice_hrs,
                "backlogs_count": backlogs_count,
                "sleep_duration": sleep_duration,
                "screen_time_hrs": screen_time_hrs,
                "family_support": family_support,
                "tuition_coaching": tuition_coaching,
                "extracurricular_club": extracurricular_club,
                "internet_facility": internet_facility,
            }
        ]
    )

    score = max(0.0, min(100.0, round(float(regressor.predict(input_df)[0]), 2)))
    pred_cls = int(classifier.predict(input_df)[0])
    pass_prob = float(classifier.predict_proba(input_df)[0][1]) * 100

    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Exam Score", f"{score} / 100")
    m2.metric("Predicted Status", "Pass" if pred_cls == 1 else "Fail")
    m3.metric("Pass Probability", f"{pass_prob:.1f}%")
