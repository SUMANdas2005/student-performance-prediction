"""Train and evaluate regression and classification models for Student Performance Prediction."""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "student_performance.csv"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"

NUMERIC_FEATURES = [
    "Hours_Studied",
    "Attendance_Percentage",
    "Previous_Score",
    "Sleep_Hours",
    "Assignments_Completed",
]
CATEGORICAL_FEATURES = [
    "Extracurricular_Activities",
    "Internet_Access",
    "Parental_Education",
]


def build_preprocessor() -> ColumnTransformer:
    """Build preprocessing transformer for numeric and categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def save_visualizations(
    df: pd.DataFrame,
    y_test_reg: pd.Series,
    y_pred_reg: np.ndarray,
    y_test_clf: pd.Series,
    y_pred_clf: np.ndarray,
) -> None:
    """Generate and save EDA and evaluation plots."""
    sns.set_theme(style="whitegrid")

    # 1. Correlation heatmap
    plt.figure(figsize=(8, 6))
    corr = df[NUMERIC_FEATURES + ["Final_Score"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

    # 2. Actual vs Predicted Final Score
    plt.figure(figsize=(7, 5))
    plt.scatter(y_test_reg, y_pred_reg, alpha=0.6, edgecolors="k", linewidth=0.4)
    lims = [min(y_test_reg.min(), y_pred_reg.min()), max(y_test_reg.max(), y_pred_reg.max())]
    plt.plot(lims, lims, "r--", lw=2, label="Ideal Fit")
    plt.xlabel("Actual Final Score")
    plt.ylabel("Predicted Final Score")
    plt.title("Actual vs Predicted Final Score (Best Regressor)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()

    # 3. Confusion Matrix
    plt.figure(figsize=(5, 4))
    cm = confusion_matrix(y_test_clf, y_pred_clf, labels=["Fail", "Pass"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=["Fail", "Pass"], yticklabels=["Fail", "Pass"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Pass/Fail Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()


def train_and_evaluate() -> dict:
    """Train regression & classification models, save best pipelines and metrics."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols]
    y_reg = df["Final_Score"]
    y_clf = df["Pass_Status"]

    X_train, X_test, y_train_reg, y_test_reg, y_train_clf, y_test_clf = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )

    # --- Regression Models ---
    regressors = {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=200, random_state=42),
        "GradientBoostingRegressor": GradientBoostingRegressor(random_state=42),
    }

    reg_results = {}
    best_reg_name, best_reg_pipeline, best_r2 = None, None, -float("inf")
    best_reg_preds = None

    for name, model in regressors.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", model)])
        pipe.fit(X_train, y_train_reg)
        preds = pipe.predict(X_test)
        r2 = r2_score(y_test_reg, preds)
        mae = mean_absolute_error(y_test_reg, preds)
        rmse = float(np.sqrt(mean_squared_error(y_test_reg, preds)))
        reg_results[name] = {"r2": round(r2, 4), "mae": round(mae, 4), "rmse": round(rmse, 4)}
        if r2 > best_r2:
            best_r2 = r2
            best_reg_name = name
            best_reg_pipeline = pipe
            best_reg_preds = preds

    # --- Classification Models ---
    classifiers = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForestClassifier": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    clf_results = {}
    best_clf_name, best_clf_pipeline, best_f1 = None, None, -float("inf")
    best_clf_preds = None

    for name, model in classifiers.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", model)])
        pipe.fit(X_train, y_train_clf)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test_clf, preds)
        f1 = f1_score(y_test_clf, preds, pos_label="Pass")
        clf_results[name] = {"accuracy": round(acc, 4), "f1_score": round(f1, 4)}
        if f1 > best_f1:
            best_f1 = f1
            best_clf_name = name
            best_clf_pipeline = pipe
            best_clf_preds = preds

    joblib.dump(best_reg_pipeline, MODELS_DIR / "best_regressor.joblib")
    joblib.dump(best_clf_pipeline, MODELS_DIR / "best_classifier.joblib")

    save_visualizations(df, y_test_reg, best_reg_preds, y_test_clf, best_clf_preds)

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
