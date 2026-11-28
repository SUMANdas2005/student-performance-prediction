"""CLI inference script for Student Performance Prediction."""

import argparse
from pathlib import Path

import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"


def predict_student(
    branch: str = "CSE",
    year_of_study: int = 3,
    commute_mode: str = "Hostel",
    daily_study_hrs: float = 5.0,
    class_attendance: float = 85.0,
    lab_participation: float = 8.0,
    midterm_score: float = 70.0,
    quiz_avg: float = 72.0,
    assignment_score: float = 78.0,
    coding_practice_hrs: float = 6.0,
    backlogs_count: int = 0,
    sleep_duration: float = 7.0,
    screen_time_hrs: float = 4.0,
    family_support: str = "High",
    tuition_coaching: str = "No",
    extracurricular_club: str = "Yes",
    internet_facility: str = "Yes",
) -> dict:
    """Load trained pipelines and predict exam score and pass/fail status."""
    regressor = joblib.load(MODELS_DIR / "best_regressor.joblib")
    classifier = joblib.load(MODELS_DIR / "best_classifier.joblib")

    sample = pd.DataFrame(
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

    predicted_score = max(0.0, min(100.0, round(float(regressor.predict(sample)[0]), 2)))
    pred_cls = int(classifier.predict(sample)[0])
    pass_proba = float(classifier.predict_proba(sample)[0][1])

    return {
        "predicted_exam_score": predicted_score,
        "predicted_status": "Pass" if pred_cls == 1 else "Fail",
        "pass_probability": round(pass_proba * 100, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict student exam score and pass status.")
    parser.add_argument("--study-hrs", type=float, default=5.0)
    parser.add_argument("--attendance", type=float, default=85.0)
    parser.add_argument("--midterm", type=float, default=70.0)
    parser.add_argument("--backlogs", type=int, default=0)
    args = parser.parse_args()

    result = predict_student(
        daily_study_hrs=args.study_hrs,
        class_attendance=args.attendance,
        midterm_score=args.midterm,
        backlogs_count=args.backlogs,
    )
    print(result)


if __name__ == "__main__":
    main()
