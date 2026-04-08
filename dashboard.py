import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load('rf_maintenance_model.pkl')

# Set up the Dashboard UI
st.set_page_config(page_title="Industry 4.0 Predictive Maintenance", layout="wide")
st.title("⚙️ Machine Health Monitoring Dashboard")
st.markdown("Adjust the simulated sensor readings below to see real-time predictive analytics.")

# Create a layout with two columns
col1, col2 = st.columns(2)

with col1:
    st.subheader("📡 Live Sensor Data Inputs")
    # Create sliders for the user to simulate data
    air_temp = st.slider("Air Temperature (K)", min_value=290.0, max_value=310.0, value=298.1)
    process_temp = st.slider("Process Temperature (K)", min_value=300.0, max_value=320.0, value=308.6)
    rot_speed = st.slider("Rotational Speed (rpm)", min_value=1100, max_value=2900, value=1500)
    torque = st.slider("Torque (Nm)", min_value=10.0, max_value=80.0, value=40.0)
    tool_wear = st.slider("Tool Wear (min)", min_value=0, max_value=260, value=50)

# Organize input into a DataFrame format the model expects
input_data = pd.DataFrame({
    'Air temperature [K]': [air_temp],
    'Process temperature [K]': [process_temp],
    'Rotational speed [rpm]': [rot_speed],
    'Torque [Nm]': [torque],
    'Tool wear [min]': [tool_wear]
})

with col2:
    st.subheader("🧠 AI Health Prediction")
    
    # Run the prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1] # Probability of failure (class 1)

    # Display results visually
    if prediction == 0:
        st.success("✅ **Status: NORMAL**")
        st.write("The machine is operating within safe parameters.")
    else:
        st.error("🚨 **Status: CRITICAL WARNING**")
        st.write("Anomalies detected! High risk of imminent machine failure.")
        
    st.metric(label="Failure Probability", value=f"{probability * 100:.1f}%")
    
    # Simple simulated logic for visual impact
    st.progress(int(probability * 100))

st.markdown("---")

st.markdown("---")
st.subheader("📊 Sensor Telemetry Overview")

# Normalize the data just for visual comparison in the chart
chart_data = pd.DataFrame(
    {
        "Current Reading": [
            (air_temp - 290) / (310 - 290) * 100, # normalized 0-100%
            (process_temp - 300) / (320 - 300) * 100,
            (rot_speed - 1100) / (2900 - 1100) * 100,
            (torque - 10) / (80 - 10) * 100,
            (tool_wear) / 260 * 100
        ]
    },
    index=["Air Temp", "Process Temp", "Speed", "Torque", "Tool Wear"]
)

st.bar_chart(chart_data)