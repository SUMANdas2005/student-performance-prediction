# 🎓 Student Performance Prediction

A Machine Learning project that predicts students' **Final Exam Scores** (regression) and **Pass/Fail Status** (classification) based on study habits, attendance, and demographic factors.

---

## 📂 Project Structure

```
student-performance-prediction/
├── data/
│   ├── generate_dataset.py      # Synthetic dataset generator
│   └── student_performance.csv  # Generated dataset (1000 rows)
├── src/
│   ├── train.py                 # Model training & evaluation
│   └── predict.py               # CLI prediction tool
├── models/                      # Saved trained model pipelines
│   ├── best_regressor.joblib
│   └── best_classifier.joblib
├── outputs/                     # Plots & metrics
│   ├── correlation_heatmap.png
│   ├── actual_vs_predicted.png
│   ├── confusion_matrix.png
│   └── metrics.json
├── app.py                       # Streamlit web app
├── requirements.txt
└── .gitignore
```

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/SUMANdas2005/student-performance-prediction.git
cd student-performance-prediction
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac
pip install -r requirements.txt
```

### 3. Generate Dataset
```bash
python data/generate_dataset.py
```

### 4. Train Models
```bash
python src/train.py
```

### 5. Run Web App
```bash
streamlit run app.py
```

### 6. CLI Prediction
```bash
python src/predict.py --hours 7 --attendance 90 --prev-score 75 --sleep 8 --assignments 9 --extracurricular Yes --internet Yes --parent-edu Bachelor
```

---

## 📊 Features Used

| Feature | Type | Description |
|---|---|---|
| Hours_Studied | Numeric | Daily study hours (0.5–12) |
| Attendance_Percentage | Numeric | Class attendance % (40–100) |
| Previous_Score | Numeric | Last exam score (25–100) |
| Sleep_Hours | Numeric | Daily sleep hours (4–10) |
| Assignments_Completed | Numeric | Assignments done out of 10 |
| Extracurricular_Activities | Categorical | Yes / No |
| Internet_Access | Categorical | Yes / No |
| Parental_Education | Categorical | High School / Bachelor / Master |

**Targets:**
- `Final_Score` — continuous (0–100)
- `Pass_Status` — binary (Pass / Fail, threshold = 55)

---

## 🤖 Models & Results

### Regression (Predict Final Score)

| Model | R² | MAE | RMSE |
|---|---|---|---|
| Linear Regression | 0.7951 | 4.61 | 5.73 |
| Random Forest | 0.7632 | 4.95 | 6.16 |
| **Gradient Boosting** ✅ | **0.8178** | **4.36** | **5.40** |

### Classification (Predict Pass/Fail)

| Model | Accuracy | F1-Score |
|---|---|---|
| **Logistic Regression** ✅ | **96.5%** | **0.9817** |
| Random Forest | 94.5% | 0.9716 |

---

## 🔧 Tech Stack

- **Python 3.13**
- **scikit-learn** — ML models & pipelines
- **pandas / numpy** — Data processing
- **matplotlib / seaborn** — Visualization
- **Streamlit** — Web application
- **joblib** — Model serialization

---

## 👨‍💻 Author

**Suman Das**
- GitHub: [@SUMANdas2005](https://github.com/SUMANdas2005)
- Email: das786390@gmail.com
