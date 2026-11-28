"""CLI inference script for Student Performance Prediction."""

import argparse
from pathlib import Path

import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"


def predict_student(
    hours_studied: float,
    attendance: float,
    previous_score: float,
    sleep_hours: float,
    assignments_completed: int,
    extracurricular: str,
    internet_access: str,
    parental_education: str,
) -> dict:
    """Load trained pipelines and predict final score and pass/fail status."""
    regressor = joblib.load(MODELS_DIR / "best_regressor.joblib")
    classifier = joblib.load(MODELS_DIR / "best_classifier.joblib")

    sample = pd.DataFrame(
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

    predicted_score = float(regressor.predict(sample)[0])
    predicted_score = max(0.0, min(100.0, round(predicted_score, 2)))
    pass_status = str(classifier.predict(sample)[0])
    pass_proba = float(classifier.predict_proba(sample)[0][list(classifier.classes_).index("Pass")])

    return {
        "predicted_final_score": predicted_score,
        "predicted_pass_status": pass_status,
        "pass_probability": round(pass_proba * 100, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict student final score and pass status.")
    parser.add_argument("--hours", type=float, default=6.0)
    parser.add_argument("--attendance", type=float, default=85.0)
    parser.add_argument("--prev-score", type=float, default=72.0)
    parser.add_argument("--sleep", type=float, default=7.5)
    parser.add_argument("--assignments", type=int, default=8)
    parser.add_argument("--extracurricular", choices=["Yes", "No"], default="Yes")
    parser.add_argument("--internet", choices=["Yes", "No"], default="Yes")
    parser.add_argument("--parent-edu", choices=["High School", "Bachelor", "Master"], default="Bachelor")
    args = parser.parse_args()

    result = predict_student(
        hours_studied=args.hours,
        attendance=args.attendance,
        previous_score=args.prev_score,
        sleep_hours=args.sleep,
        assignments_completed=args.assignments,
        extracurricular=args.extracurricular,
        internet_access=args.internet,
        parental_education=args.parent_edu,
    )
    print(result)


if __name__ == "__main__":
    main()
