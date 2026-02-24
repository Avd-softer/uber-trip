import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt
import time

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------
st.set_page_config(
    page_title="Uber Trip Demand Prediction System",
    page_icon="🚕",
    layout="wide"
)

# ---------------------------------------------------
# CUSTOM CSS (ANIMATED BACKGROUND + PREMIUM UI)
# ---------------------------------------------------
st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;500;700;800&display=swap');

html, body, [class*="css"]  {
    font-family: 'Poppins', sans-serif;
}

/* Animated Gradient Background */
.stApp {
    background: linear-gradient(-45deg, #141E30, #243B55, #1f4037, #0f2027);
    background-size: 400% 400%;
    animation: gradientBG 15s ease infinite;
    color: white;
}

@keyframes gradientBG {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}

/* Main Title */
.big-title {
    font-size: 42px;
    font-weight: 800;
    text-align: center;
    color: #ffffff;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #dcdcdc;
    margin-bottom: 30px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f2027, #203a43);
    color: white;
}

/* Button Styling */
.stButton>button {
    background: linear-gradient(90deg,#00c6ff,#0072ff);
    color: white;
    border-radius: 12px;
    font-size: 18px;
    padding: 10px 24px;
    border: none;
    transition: 0.3s;
}

.stButton>button:hover {
    transform: scale(1.05);
    background: linear-gradient(90deg,#ff512f,#dd2476);
}

/* Footer */
.footer {
    position: fixed;
    bottom: 10px;
    width: 100%;
    text-align: center;
    color: #ffffff;
    font-size: 14px;
    opacity: 0.8;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# TITLE SECTION
# ---------------------------------------------------
st.markdown('<p class="big-title">🚕 Uber Trip Demand Prediction System</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Machine Learning Forecasting Model (XGBoost)</p>', unsafe_allow_html=True)

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------
model = joblib.load("uber_xgb_model.pkl")

# ---------------------------------------------------
# SIDEBAR INPUT
# ---------------------------------------------------
st.sidebar.header("📊 Enter Last 7 Days Trip Data")

inputs = []

for i in range(7):
    val = st.sidebar.number_input(
        f"Day {i+1} Trips",
        min_value=0,
        value=1000,
        step=10
    )
    inputs.append(val)

# ---------------------------------------------------
# PREDICTION BUTTON
# ---------------------------------------------------
if st.sidebar.button("🚀 Predict Next Day Demand"):

    with st.spinner("Analyzing trend..."):
        time.sleep(1.5)

    prediction = model.predict([inputs])[0]

    # ---------------------------------------------------
    # PREMIUM PREDICTION CARD (FIXED VISIBILITY ISSUE)
    # ---------------------------------------------------
    st.markdown(f"""
    <div style="
    background: rgba(0,0,0,0.65);
    padding: 30px;
    border-radius: 20px;
    text-align: center;
    box-shadow: 0 0 25px rgba(0,255,255,0.6);
    margin-top: 25px;
    backdrop-filter: blur(10px);
    ">
        <h2 style="color:#ffffff; letter-spacing:1px;">
            🚕 Predicted Next Day Trips
        </h2>
        <h1 style="
            font-size:55px;
            color:#00f2fe;
            font-weight:800;
            text-shadow: 0 0 15px #00f2fe;
        ">
            {int(prediction)}
        </h1>
    </div>
    """, unsafe_allow_html=True)

    # ---------------------------------------------------
    # GRAPH SECTION
    # ---------------------------------------------------
    fig, ax = plt.subplots(figsize=(10,5))

    ax.plot(range(1,8), inputs,
            marker='o',
            linewidth=2,
            color='#00f2fe',
            label="Previous 7 Days")

    ax.plot(8, prediction,
            marker='o',
            markersize=12,
            color='#ff512f',
            label="Predicted Day")

    ax.set_title("Trip Trend Forecast",
                 fontsize=16,
                 fontweight='bold')

    ax.set_xlabel("Day")
    ax.set_ylabel("Trips")
    ax.legend()
    ax.grid(alpha=0.3)

    st.pyplot(fig)

# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------
st.markdown("""
<div class="footer">
© 2026 Avadhut Upadhye | UM
</div>
""", unsafe_allow_html=True)