
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------
st.set_page_config(
    page_title="IPL Predictor AI",
    page_icon="🏏",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

# -------------------------------
# LOAD MODEL AND DATA
# -------------------------------
@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "ipl_winning_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "matches[1].csv")


try:
    model = load_model()
    matches = load_data()
except Exception as e:
    st.error("Unable to load the model or dataset.")
    st.code(str(e))
    st.stop()


# -------------------------------
# CUSTOM DESIGN
# -------------------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #07152e, #102b50);
    color: white;
}
.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    color: #f5c542;
}
.subtitle {
    text-align: center;
    font-size: 17px;
    color: #dce6f5;
}
.winner-card {
    background: linear-gradient(135deg, #f5c542, #ff9f1c);
    padding: 30px;
    border-radius: 18px;
    text-align: center;
    color: #07152e;
    margin-top: 20px;
}
.winner-card h1 {
    font-size: 34px;
}
</style>
""", unsafe_allow_html=True)


# -------------------------------
# HEADER
# -------------------------------
st.markdown(
    '<div class="main-title">🏏 IPL PREDICTOR AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-Powered IPL Winning Team Prediction System</div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()

# -------------------------------
# TEAM AND VENUE OPTIONS
# -------------------------------
teams = sorted(
    set(matches["team1"].dropna()) |
    set(matches["team2"].dropna())
)

venues = sorted(matches["venue"].dropna().unique())

seasons = sorted(
    matches["season"].dropna().astype(int).unique(),
    reverse=True
)

# -------------------------------
# INPUT SECTION
# -------------------------------
st.subheader("🏆 Enter Match Details")

col1, col2 = st.columns(2)

with col1:
    team1 = st.selectbox("Select Team 1", teams)

    season = st.selectbox(
        "Select IPL Season",
        seasons
    )

    venue = st.selectbox(
        "Select Match Venue",
        venues
    )

with col2:
    team2_options = [team for team in teams if team != team1]

    team2 = st.selectbox(
        "Select Team 2",
        team2_options
    )

    toss_decision = st.selectbox(
        "Toss Decision",
        ["bat", "field"]
    )

    toss_winner = st.selectbox(
        "Toss Winner",
        [team1, team2]
    )

st.write("")

# -------------------------------
# PREDICTION
# -------------------------------
if st.button("🚀 PREDICT MATCH WINNER", use_container_width=True):

    input_data = pd.DataFrame([{
        "season": int(season),
        "team1": str(team1),
        "team2": str(team2),
        "toss_winner": str(toss_winner),
        "toss_decision": str(toss_decision),
        "venue": str(venue)
    }])

    try:
        # Match input column order to training features
        input_data = input_data[
            ["season", "team1", "team2",
             "toss_winner", "toss_decision", "venue"]
        ]

        probabilities = model.predict_proba(input_data)[0]
        classes = list(model.classes_)

        # Class 1 means Team 1 wins.
        # Class 0 means Team 2 wins.
        team1_probability = float(
            probabilities[classes.index(1)]
        ) * 100

        team2_probability = float(
            probabilities[classes.index(0)]
        ) * 100

        if team1_probability >= team2_probability:
            predicted_winner = team1
        else:
            predicted_winner = team2

        st.divider()
        st.subheader("🎯 AI Prediction Result")

        st.markdown(
            f"""
            <div class="winner-card">
                <h2>🏆 Predicted Winning Team</h2>
                <h1>{predicted_winner}</h1>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")
        st.subheader("📊 Winning Probability")

        c1, c2 = st.columns(2)

        with c1:
            st.metric(
                label=team1,
                value=f"{team1_probability:.2f}%"
            )
            st.progress(
                min(max(team1_probability / 100, 0.0), 1.0)
            )

        with c2:
            st.metric(
                label=team2,
                value=f"{team2_probability:.2f}%"
            )
            st.progress(
                min(max(team2_probability / 100, 0.0), 1.0)
            )

        st.success(
            f"According to the model, {predicted_winner} has the higher predicted winning probability!"
        )

        st.warning(
            "This is an experimental machine-learning prediction, not a guaranteed match result. "
            "The model's earlier test accuracy was approximately 49.54%."
        )

    except Exception as e:
        st.error("Prediction failed. Please check the model and input data.")
        st.code(str(e))


# -------------------------------
# FOOTER
# -------------------------------
st.divider()

st.markdown(
    "<center>🏏 IPL Predictor AI | Machine Learning Project</center>",
    unsafe_allow_html=True
)
