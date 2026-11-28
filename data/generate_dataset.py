"""Generate a realistic synthetic dataset for Student Performance Prediction."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_student_data(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Create a reproducible student performance dataset."""
    rng = np.random.default_rng(seed)

    hours_studied = np.clip(rng.normal(5.5, 2.2, n_samples), 0.5, 12.0).round(1)
    attendance = np.clip(rng.normal(80.0, 12.0, n_samples), 40.0, 100.0).round(1)
    previous_score = np.clip(rng.normal(68.0, 14.0, n_samples), 25.0, 99.0).round(1)
    sleep_hours = np.clip(rng.normal(7.0, 1.2, n_samples), 4.0, 10.0).round(1)
    assignments_completed = rng.integers(2, 11, size=n_samples)

    extracurricular = rng.choice(["Yes", "No"], size=n_samples, p=[0.45, 0.55])
    internet_access = rng.choice(["Yes", "No"], size=n_samples, p=[0.82, 0.18])
    parental_education = rng.choice(
        ["High School", "Bachelor", "Master"], size=n_samples, p=[0.40, 0.40, 0.20]
    )

    # Compute realistic final score with domain-driven weights and small noise
    sleep_bonus = np.where((sleep_hours >= 6.5) & (sleep_hours <= 8.5), 3.0, -2.0)
    extra_bonus = np.where(extracurricular == "Yes", 2.0, 0.0)
    internet_bonus = np.where(internet_access == "Yes", 2.5, 0.0)
    parent_bonus = np.select(
        [parental_education == "Master", parental_education == "Bachelor"],
        [4.0, 2.0],
        default=0.0,
    )

    raw_score = (
        -5.0
        + 3.5 * hours_studied
        + 0.25 * attendance
        + 0.40 * previous_score
        + 1.5 * assignments_completed
        + sleep_bonus
        + extra_bonus
        + internet_bonus
        + parent_bonus
        + rng.normal(0, 5.0, n_samples)
    )

    final_score = np.clip(raw_score, 0.0, 100.0).round(1)
    pass_status = np.where(final_score >= 55.0, "Pass", "Fail")

    return pd.DataFrame(
        {
            "Hours_Studied": hours_studied,
            "Attendance_Percentage": attendance,
            "Previous_Score": previous_score,
            "Sleep_Hours": sleep_hours,
            "Assignments_Completed": assignments_completed,
            "Extracurricular_Activities": extracurricular,
            "Internet_Access": internet_access,
            "Parental_Education": parental_education,
            "Final_Score": final_score,
            "Pass_Status": pass_status,
        }
    )


def main() -> None:
    output_path = Path(__file__).resolve().parent / "student_performance.csv"
    df = generate_student_data()
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} rows to {output_path}")


if __name__ == "__main__":
    main()
