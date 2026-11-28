"""Train and evaluate classification & regression models on university_student_records.csv."""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "university_student_records.csv"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"

NUMERIC_FEATURES = [
    "year_of_study",
    "daily_study_hrs",
    "class_attendance",
    "lab_participation",
    "midterm_score",
    "quiz_avg",
    "assignment_score",
    "coding_practice_hrs",
    "backlogs_count",
    "sleep_duration",
    "screen_time_hrs",
]
CATEGORICAL_FEATURES = [
    "branch",
    "commute_mode",
    "family_support",
    "tuition_coaching",
    "extracurricular_club",
    "internet_facility",
]


def build_preprocessor() -> ColumnTransformer:
    """Build preprocessing pipeline with imputation, scaling, and one-hot encoding."""
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )


def save_visualizations(
    df: pd.DataFrame,
    y_test_reg: pd.Series,
    y_pred_reg: np.ndarray,
    y_test_cls: pd.Series,
    y_pred_cls: np.ndarray,
) -> None:
    """Save correlation heatmap, actual vs predicted scatter, and confusion matrix."""
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(10, 8))
    corr = df[NUMERIC_FEATURES + ["exam_score"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="YlGnBu")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.scatter(y_test_reg, y_pred_reg, alpha=0.65, color="#2a9d8f", edgecolors="k", linewidth=0.4)
    lims = [min(y_test_reg.min(), y_pred_reg.min()), max(y_test_reg.max(), y_pred_reg.max())]
    plt.plot(lims, lims, "r--", lw=2, label="Ideal Fit")
    plt.xlabel("Actual Exam Score")
    plt.ylabel("Predicted Exam Score")
    plt.title("Actual vs Predicted Exam Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()

    plt.figure(figsize=(5, 4))
    cm = confusion_matrix(y_test_cls, y_pred_cls, labels=[0, 1])
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu", xticklabels=["Fail", "Pass"], yticklabels=["Fail", "Pass"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Pass/Fail Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()


def train_and_evaluate() -> dict:
    """Clean dataset, train models, evaluate, and save artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)

    # Cap outliers in daily_study_hrs
    q1, q3 = df["daily_study_hrs"].quantile(0.25), df["daily_study_hrs"].quantile(0.75)
    iqr = q3 - q1
    df["daily_study_hrs"] = df["daily_study_hrs"].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)

    df["grade_status"] = (df["exam_score"] >= 55).astype(int)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_reg = df["exam_score"]
    y_cls = df["grade_status"]

    X_train, X_test, y_train_reg, y_test_reg, y_train_cls, y_test_cls = train_test_split(
        X, y_reg, y_cls, test_size=0.2, random_state=42, stratify=y_cls
    )

    regressors = {
        "Ridge": Ridge(alpha=1.0),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=200, random_state=42),
        "GradientBoostingRegressor": GradientBoostingRegressor(random_state=42),
    }

    reg_results = {}
    best_reg_name, best_reg_pipe, best_r2, best_reg_preds = None, None, -float("inf"), None
    for name, model in regressors.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", model)])
        pipe.fit(X_train, y_train_reg)
        preds = pipe.predict(X_test)
        r2 = r2_score(y_test_reg, preds)
        reg_results[name] = {
            "r2": round(r2, 4),
            "mae": round(mean_absolute_error(y_test_reg, preds), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test_reg, preds))), 4),
        }
        if r2 > best_r2:
            best_r2, best_reg_name, best_reg_pipe, best_reg_preds = r2, name, pipe, preds

    classifiers = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "GradientBoostingClassifier": GradientBoostingClassifier(random_state=42),
        "ExtraTreesClassifier": ExtraTreesClassifier(n_estimators=200, random_state=42),
        "GaussianNB": GaussianNB(),
        "MLPClassifier": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
    }

    clf_results = {}
    best_clf_name, best_clf_pipe, best_acc, best_clf_preds = None, None, -float("inf"), None
    for name, model in classifiers.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", model)])
        pipe.fit(X_train, y_train_cls)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test_cls, preds)
        clf_results[name] = {
            "accuracy": round(acc, 4),
            "f1_score": round(f1_score(y_test_cls, preds), 4),
            "roc_auc": round(roc_auc_score(y_test_cls, probs), 4),
        }
        if acc > best_acc:
            best_acc, best_clf_name, best_clf_pipe, best_clf_preds = acc, name, pipe, preds

    joblib.dump(best_reg_pipe, MODELS_DIR / "best_regressor.joblib")
    joblib.dump(best_clf_pipe, MODELS_DIR / "best_classifier.joblib")
    save_visualizations(df, y_test_reg, best_reg_preds, y_test_cls, best_clf_preds)

    metrics = {
        "dataset_rows": len(df),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "best_regressor": best_reg_name,
        "regression_metrics": reg_results,
        "best_classifier": best_clf_name,
        "classification_metrics": clf_results,
    }
    (OUTPUTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    train_and_evaluate()
