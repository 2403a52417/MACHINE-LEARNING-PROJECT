import pandas as pd
from sklearn.ensemble import RandomForestClassifier

print("Running NEW CODE ✅")

# Load dataset (correct file name)
data = pd.read_csv("road_accident_severity_500.txt")

print("Dataset loaded successfully!")

# Convert text to numbers
data = pd.get_dummies(data)

# Split features and target
X = data.drop("Accident_Severity", axis=1)
y = data["Accident_Severity"]

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X, y)

print("Model trained successfully!")