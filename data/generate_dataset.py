"""Generate a realistic university student dataset for ML analysis and prediction."""

from pathlib import Path
import numpy as np
import pandas as pd


FIRST_NAMES = [
    "Aarav", "Ananya", "Arjun", "Debjit", "Ishita", "Kunal", "Megha", "Nikhil",
    "Priya", "Rahul", "Ritam", "Sayantan", "Shreya", "Sneha", "Soumya", "Subham",
    "Suman", "Swati", "Tania", "Vikram",
]
LAST_NAMES = [
    "Banerjee", "Basu", "Bhattacharya", "Chakraborty", "Chatterjee", "Das",
    "Dey", "Ghosh", "Mondal", "Mukherjee", "Nandi", "Pal", "Roy", "Saha", "Sen",
]


def generate_dataset(n_samples: int = 350, seed: int = 2026) -> pd.DataFrame:
    """Generate distinct student academic dataset with realistic noise, nulls, and outliers."""
    rng = np.random.default_rng(seed)

    roll_nos = [f"UNI26{100 + i}" for i in range(n_samples)]
    names = [
        f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        for _ in range(n_samples)
    ]
    branches = rng.choice(["CSE", "AI & ML", "Data Science", "ECE", "BCA"], size=n_samples, p=[0.30, 0.25, 0.20, 0.15, 0.10])
    year_of_study = rng.integers(1, 5, size=n_samples)
    commute_mode = rng.choice(["Hostel", "Bus", "Local Train", "Walk"], size=n_samples, p=[0.30, 0.30, 0.25, 0.15])

    daily_study_hrs = np.clip(rng.normal(4.2, 1.6, n_samples), 0.5, 9.5).round(1)
    class_attendance = np.clip(rng.normal(78.0, 13.0, n_samples), 35.0, 100.0).round(1)
    lab_participation = np.clip(rng.normal(7.0, 1.8, n_samples), 1.0, 10.0).round(1)
    midterm_score = np.clip(rng.normal(62.0, 16.0, n_samples), 15.0, 98.0).round(1)
    quiz_avg = np.clip(rng.normal(65.0, 15.0, n_samples), 20.0, 100.0).round(1)
    assignment_score = np.clip(rng.normal(72.0, 14.0, n_samples), 25.0, 100.0).round(1)
    coding_practice_hrs = np.clip(rng.normal(5.0, 3.0, n_samples), 0.0, 15.0).round(1)
    backlogs_count = rng.choice([0, 1, 2, 3], size=n_samples, p=[0.62, 0.22, 0.11, 0.05])
    sleep_duration = np.clip(rng.normal(6.9, 1.1, n_samples), 4.0, 9.5).round(1)
    screen_time_hrs = np.clip(rng.normal(4.5, 1.8, n_samples), 1.0, 10.0).round(1)

    family_support = rng.choice(["High", "Medium", "Low"], size=n_samples, p=[0.45, 0.40, 0.15])
    tuition_coaching = rng.choice(["Yes", "No"], size=n_samples, p=[0.38, 0.62])
    extracurricular_club = rng.choice(["Yes", "No"], size=n_samples, p=[0.42, 0.58])
    internet_facility = rng.choice(["Yes", "No"], size=n_samples, p=[0.85, 0.15])

    support_bonus = np.select([family_support == "High", family_support == "Medium"], [3.5, 1.5], default=0.0)
    coaching_bonus = np.where(tuition_coaching == "Yes", 2.0, 0.0)
    internet_bonus = np.where(internet_facility == "Yes", 2.5, 0.0)

    raw_score = (
        4.0
        + 2.8 * daily_study_hrs
        + 0.18 * class_attendance
        + 0.75 * lab_participation
        + 0.34 * midterm_score
        + 0.14 * quiz_avg
        + 0.12 * assignment_score
        + 0.45 * coding_practice_hrs
        - 4.8 * backlogs_count
        - 0.6 * screen_time_hrs
        + support_bonus
        + coaching_bonus
        + internet_bonus
        + rng.normal(0, 4.5, n_samples)
    )
    exam_score = np.clip(raw_score, 10.0, 99.0).round(1)

    df = pd.DataFrame(
        {
            "roll_no": roll_nos,
            "name": names,
            "branch": branches,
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
            "exam_score": exam_score,
        }
    )

    # Inject a few realistic missing values for data cleaning demonstration
    for col, count in [("sleep_duration", 6), ("family_support", 5), ("screen_time_hrs", 4)]:
        idx = rng.choice(df.index, size=count, replace=False)
        df.loc[idx, col] = np.nan

    # Inject 3 outliers in daily_study_hrs for IQR clipping demonstration
    outlier_idx = rng.choice(df.index, size=3, replace=False)
    df.loc[outlier_idx, "daily_study_hrs"] = [16.5, 18.0, 15.2]

    # Inject 4 duplicate rows for deduplication demonstration
    df = pd.concat([df, df.iloc[[10, 45, 120, 210]]], ignore_index=True)
    return df


def main() -> None:
    out_path = Path(__file__).resolve().parent / "university_student_records.csv"
    df = generate_dataset()
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows and {df.shape[1]} columns to {out_path}")


if __name__ == "__main__":
    main()
