"""Streamlit web application for Student Performance Prediction."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    /* ── Global ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        min-height: 100vh;
    }

    /* hide streamlit chrome */
    #MainMenu, header, footer { visibility: hidden; }

    /* ── Hero banner ── */
    .hero {
        text-align: center;
        padding: 2.5rem 1rem 1.5rem;
    }
    .hero h1 {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.4rem;
    }
    .hero p {
        color: #94a3b8;
        font-size: 1.05rem;
        margin: 0;
    }

    /* ── Section card ── */
    .card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 16px;
        padding: 1.6rem 1.8rem;
        margin-bottom: 1.2rem;
        backdrop-filter: blur(8px);
    }
    .card-title {
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #a78bfa;
        margin-bottom: 1rem;
    }

    /* hide slider floating value tooltip + min/max labels only */
    div[data-testid="stThumbValue"] { display: none !important; }
    [data-testid="stThumbValue"] { display: none !important; }
    [data-testid="stTickBarMin"] { display: none !important; }
    [data-testid="stTickBarMax"] { display: none !important; }

    /* ── Sliders ── */
    .stSlider > div > div > div > div { background: #a78bfa !important; }
    .stSlider [data-baseweb="slider"] > div:first-child {
        background: rgba(167,139,250,0.2) !important;
    }

    /* ── Select boxes ── */
    .stSelectbox > div > div {
        background: rgba(255,255,255,0.07) !important;
        border: 1px solid rgba(167,139,250,0.4) !important;
        border-radius: 10px !important;
        color: #e2e8f0 !important;
    }

    /* ── Predict button ── */
    .stButton > button {
        width: 100%;
        padding: 0.85rem;
        font-size: 1.1rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        background: linear-gradient(90deg, #7c3aed, #2563eb);
        color: white;
        border: none;
        border-radius: 12px;
        cursor: pointer;
        transition: opacity 0.2s;
        margin-top: 0.5rem;
    }
    .stButton > button:hover { opacity: 0.88; }

    /* ── Result cards ── */
    .result-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 1rem;
        margin-top: 1.5rem;
    }
    .result-card {
        border-radius: 16px;
        padding: 1.4rem 1rem;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.12);
    }
    .result-card.score  { background: linear-gradient(135deg,#1e3a5f,#1e4080); }
    .result-card.status-pass { background: linear-gradient(135deg,#064e3b,#065f46); }
    .result-card.status-fail { background: linear-gradient(135deg,#7f1d1d,#991b1b); }
    .result-card.prob   { background: linear-gradient(135deg,#312e81,#4c1d95); }
    .result-label {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: rgba(255,255,255,0.6);
        margin-bottom: 0.5rem;
    }
    .result-value {
        font-size: 2rem;
        font-weight: 700;
        color: #ffffff;
    }
    .result-icon { font-size: 1.5rem; margin-bottom: 0.3rem; }

    /* ── Progress bar ── */
    .prob-bar-bg {
        background: rgba(255,255,255,0.12);
        border-radius: 999px;
        height: 8px;
        margin-top: 0.6rem;
        overflow: hidden;
    }
    .prob-bar-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg,#a78bfa,#60a5fa);
    }

    label, .stSlider label { color: #cbd5e1 !important; font-size: 0.9rem !important; }
</style>
""", unsafe_allow_html=True)

# JS: continuously remove slider value tooltips and tick labels on hover
components.html("""
<script>
const hide = () => {
  const selectors = [
    '[data-testid="stThumbValue"]',
    '[data-testid="stTickBarMin"]',
    '[data-testid="stTickBarMax"]'
  ];
  selectors.forEach(sel => {
    document.querySelectorAll(sel).forEach(el => {
      el.style.setProperty('display', 'none', 'important');
      el.style.setProperty('visibility', 'hidden', 'important');
      el.style.setProperty('opacity', '0', 'important');
    });
  });
};
hide();
const observer = new MutationObserver(hide);
observer.observe(document.body, { childList: true, subtree: true, attributes: true });
</script>
""", height=0)


@st.cache_resource
def load_models():
    reg = joblib.load(MODELS_DIR / "best_regressor.joblib")
    clf = joblib.load(MODELS_DIR / "best_classifier.joblib")
    return reg, clf


regressor, classifier = load_models()

# ── Hero ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🎓 Student Performance Prediction</h1>
    <p>Enter student details below to predict the <strong style="color:#a78bfa">Final Score</strong>
       and <strong style="color:#60a5fa">Pass / Fail Status</strong> using Machine Learning.</p>
</div>
""", unsafe_allow_html=True)

# ── Input form ────────────────────────────────────────────────────────
col_l, col_r = st.columns(2, gap="large")

with col_l:
    st.markdown('<div class="card"><div class="card-title">📚 Study & Attendance</div>', unsafe_allow_html=True)
    hours_studied         = st.slider("Hours Studied (per day)", 0.5, 12.0, 6.0, 0.5)
    attendance            = st.slider("Attendance Percentage (%)", 40.0, 100.0, 85.0, 1.0)
    previous_score        = st.slider("Previous Exam Score", 25.0, 100.0, 72.0, 1.0)
    sleep_hours           = st.slider("Sleep Hours (per day)", 4.0, 10.0, 7.5, 0.5)
    st.markdown('</div>', unsafe_allow_html=True)

with col_r:
    st.markdown('<div class="card"><div class="card-title">🌐 Personal & Background</div>', unsafe_allow_html=True)
    assignments_completed = st.slider("Assignments Completed (out of 10)", 0, 10, 8)
    extracurricular       = st.selectbox("Extracurricular Activities", ["Yes", "No"])
    internet_access       = st.selectbox("Internet Access at Home", ["Yes", "No"])
    parental_education    = st.selectbox("Parental Education Level", ["High School", "Bachelor", "Master"])
    st.markdown('</div>', unsafe_allow_html=True)

# ── Predict button ────────────────────────────────────────────────────
_, btn_col, _ = st.columns([1, 2, 1])
with btn_col:
    predict_clicked = st.button("🔮 Predict Performance")

# ── Results ───────────────────────────────────────────────────────────
if predict_clicked:
    input_df = pd.DataFrame([{
        "Hours_Studied": hours_studied,
        "Attendance_Percentage": attendance,
        "Previous_Score": previous_score,
        "Sleep_Hours": sleep_hours,
        "Assignments_Completed": assignments_completed,
        "Extracurricular_Activities": extracurricular,
        "Internet_Access": internet_access,
        "Parental_Education": parental_education,
    }])

    score     = float(regressor.predict(input_df)[0])
    score     = max(0.0, min(100.0, round(score, 1)))
    status    = str(classifier.predict(input_df)[0])
    pass_idx  = list(classifier.classes_).index("Pass")
    pass_prob = float(classifier.predict_proba(input_df)[0][pass_idx]) * 100

    status_class = "status-pass" if status == "Pass" else "status-fail"
    status_icon  = "✅" if status == "Pass" else "❌"
    score_color  = "#34d399" if score >= 55 else "#f87171"

    st.markdown(f"""
    <div class="result-grid">
        <div class="result-card score">
            <div class="result-icon">📊</div>
            <div class="result-label">Predicted Final Score</div>
            <div class="result-value" style="color:{score_color}">{score} <span style="font-size:1rem;color:#94a3b8">/ 100</span></div>
        </div>
        <div class="result-card {status_class}">
            <div class="result-icon">{status_icon}</div>
            <div class="result-label">Pass / Fail Status</div>
            <div class="result-value">{status}</div>
        </div>
        <div class="result-card prob">
            <div class="result-icon">📈</div>
            <div class="result-label">Pass Probability</div>
            <div class="result-value">{pass_prob:.1f}<span style="font-size:1rem;color:#94a3b8">%</span></div>
            <div class="prob-bar-bg">
                <div class="prob-bar-fill" style="width:{pass_prob:.1f}%"></div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
