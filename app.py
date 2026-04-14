import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Load dataset
data = pd.read_csv("road_accident_severity_500.txt")

# Convert text to numbers
data = pd.get_dummies(data)

# Split data
X = data.drop("Accident_Severity", axis=1)
y = data["Accident_Severity"]

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# App title
st.title("🚗 Accident Severity Prediction")

st.write("Enter details to predict accident severity")

# User input
age = st.slider("Driver Age", 18, 70, 25)
speed = st.slider("Speed", 40, 120, 60)
vehicles = st.slider("Number of Vehicles", 1, 6, 2)

# Prediction button
if st.button("Predict"):
    input_data = pd.DataFrame({
        "Driver_Age": [age],
        "Speed_Limit": [speed],
        "Number_of_Vehicles": [vehicles]
    })

    input_data = input_data.reindex(columns=X.columns, fill_value=0)

    result = model.predict(input_data)[0]

    if result == 0:
        st.success("🚦 Severity: Minor")
    elif result == 1:
        st.warning("⚠️ Severity: Serious")
    else:
        st.error("🚨 Severity: Fatal")