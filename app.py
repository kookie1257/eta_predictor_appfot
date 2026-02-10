import streamlit as st
import pandas as pd
import joblib
from datetime import datetime
import time

# Load trained AI model
model = joblib.load("eta_model.pkl")

# Page Title
st.title("🚌 AI ETA Predictor for Bus Stops with Countdown")

# Load the data
data = pd.read_csv("data5.csv")

# Get current hour
current_hour = datetime.now().hour

# Display prediction for each stop
for index, row in data.iterrows():
    st.markdown("----")
    st.subheader(f"📍 Stop: {row['stop_name']}")

    # Predict ETA using AI model
    features = [[row['distance_km'], current_hour]]
    predicted_eta = model.predict(features)[0]
    predicted_eta = round(predicted_eta)

    st.write(f"**Estimated Time of Arrival:** {predicted_eta} minutes")

    # Show Countdown Timer (optional)
    with st.expander("⏱ Show Countdown"):
        countdown_seconds = predicted_eta * 60  # Convert to seconds
        st.write("Countdown Timer (fast simulation)")

        # Show a fake live countdown with short delay
        for remaining in range(countdown_seconds, 0, -15):
            mins, secs = divmod(remaining, 60)
            st.info(f"🕒 {mins} min {secs} sec remaining")
            time.sleep(0.1)  # Fast simulate
