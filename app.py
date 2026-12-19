
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="IPL Predictor AI",
    page_icon="🏏",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "ipl_winning_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "matches[1].csv")

model = load_model()
matches = load_data()

teams = sorted(
    set(matches["team1"].dropna()) |
    set(matches["team2"].dropna())
)

venues = sorted(matches["venue"].dropna().unique())

# Professional dashboard styling
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101b35, #172c4c);
    color: white;
}
h1, h2, h3, p, label {
    color: white !important;
}
.hero {
    background: linear-gradient(120deg, #243e67, #345b87);
    padding: 30px;
    border-radius: 18px;
    text-align: center;
    margin-bottom: 25px;
}
.winner {
    background: linear-gradient(120deg, #d99b25, #f5ce68);
    color: #18243b;
    padding: 24px;
    border-radius: 16px;
    text-align: center;
    margin-top: 20px;
}
.winner h1, .winner p {
    color: #18243b !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>🏏 IPL PREDICTOR AI</h1>
    <p>Your AI-powered cricket match prediction dashboard</p>
</div>
""", unsafe_allow_html=True)

st.subheader("⚙️ Enter Match Details")
st.write("Choose the teams and match conditions below.")

col1, col2 = st.columns(2)

with col1:
    team1 = st.selectbox("🏏 Team 1", teams)
    season = st.number_input(
        "📅 IPL Season",
        min_value=2008,
        max_value=2030,
        value=2026
    )
    toss_winner = st.selectbox(
        "🪙 Toss Winner",
        [team1] + [t for t in teams if t != team1]
    )

with col2:
    team2 = st.selectbox(
        "🏏 Team 2",
        [t for t in teams if t != team1]
    )
    venue = st.selectbox("🏟️ Stadium", venues)
    toss_decision = st.selectbox(
        "Toss Decision",
        ["bat", "field"]
    )

st.markdown("---")

if st.button("🏆 PREDICT WINNING TEAM", use_container_width=True):

    input_data = pd.DataFrame([{
        "season": season,
        "team1": team1,
        "team2": team2,
        "toss_winner": toss_winner,
        "toss_decision": toss_decision,
        "venue": venue
    }])

    input_data = input_data.astype(str)

probabilities = model.predict_proba(input_data)[0]
    classes = list(model.classes_)

    team1_prob = probabilities[classes.index(1)] * 100
    team2_prob = probabilities[classes.index(0)] * 100

    winner = team1 if team1_prob >= team2_prob else team2
    winner_prob = max(team1_prob, team2_prob)

    st.markdown(f"""
    <div class="winner">
        <h2>🏆 AI PREDICTED WINNER</h2>
        <h1>{winner}</h1>
        <p>Higher estimated winning probability</p>
        <h2>{winner_prob:.1f}%</h2>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 📊 Winning Probability Comparison")

    c1, c2 = st.columns(2)

    with c1:
        st.metric(team1, f"{team1_prob:.1f}%")
        st.progress(int(round(team1_prob)))

    with c2:
        st.metric(team2, f"{team2_prob:.1f}%")
        st.progress(int(round(team2_prob)))

    st.info(
        f"Based on the supplied match details, the model favours "
        f"{winner}."
    )

    st.warning(
        "This is an experimental statistical prediction, not a "
        "guaranteed match result. Initial test accuracy was 49.54%."
    )

st.markdown("---")
st.caption("IPL Predictor AI | Machine Learning Project")
