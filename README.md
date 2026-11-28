# 🎓 Student Academic Performance Prediction

A complete Machine Learning project that performs **Exploratory Data Analysis (EDA)**, **Data Cleaning**, **Classification (Pass/Fail)**, and **Regression (Exact Exam Score Prediction)** on university student records, along with an interactive **Streamlit** web application.

---

## 📂 Project Structure

```
student-performance-prediction/
├── Student_Performance_ML_Project.ipynb  # Full EDA, visualizations & ML notebook
├── data/
│   ├── generate_dataset.py               # Reproducible dataset generator
│   └── university_student_records.csv    # Student dataset (354 raw / 350 clean rows)
├── src/
│   ├── train.py                          # Training & evaluation pipeline
│   └── predict.py                        # CLI prediction script
├── models/
│   ├── best_regressor.joblib             # Best regression pipeline (Ridge)
│   └── best_classifier.joblib            # Best classification pipeline (LogisticRegression)
├── outputs/
│   ├── correlation_heatmap.png
│   ├── actual_vs_predicted.png
│   ├── confusion_matrix.png
│   └── metrics.json
├── app.py                                # Streamlit web app
├── requirements.txt
└── .gitignore
```

---

## 📊 Dataset Overview

`data/university_student_records.csv` contains 20 academic, behavioral, and demographic attributes:
- **Academic:** `branch`, `year_of_study`, `midterm_score`, `quiz_avg`, `assignment_score`, `lab_participation`, `backlogs_count`
- **Habits & Background:** `daily_study_hrs`, `class_attendance`, `coding_practice_hrs`, `sleep_duration`, `screen_time_hrs`, `commute_mode`, `family_support`, `tuition_coaching`, `extracurricular_club`, `internet_facility`
- **Targets:** `exam_score` (continuous 0–100) and `grade_status` (`Pass` if `exam_score >= 55`, else `Fail`)

---

## 🤖 Models & Observed Results

### Classification (Pass / Fail)
| Model | Accuracy | F1-Score | ROC-AUC |
|---|---|---|---|
| **Logistic Regression** | **98.57%** | **0.9927** | **1.0000** |
| Gradient Boosting | 98.57% | 0.9927 | 0.9338 |
| Extra Trees | 97.14% | 0.9855 | 0.8309 |
| Neural Network (MLP) | 97.14% | 0.9855 | 1.0000 |
| Naive Bayes (GaussianNB) | 47.14% | 0.6263 | 0.8603 |

### Regression (Final Exam Score)
| Model | R² | MAE | RMSE |
|---|---|---|---|
| **Ridge Regression** | **0.8136** | **3.84** | **4.70** |
| Gradient Boosting Regressor | 0.6985 | 5.06 | 5.98 |
| Random Forest Regressor | 0.5480 | 6.02 | 7.33 |

---

## 🚀 How to Run

```bash
git clone https://github.com/SUMANdas2005/student-performance-prediction.git
cd student-performance-prediction
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python src/train.py
streamlit run app.py
```

---

## 👨‍💻 Author
**Suman Das** — [GitHub @SUMANdas2005](https://github.com/SUMANdas2005)
