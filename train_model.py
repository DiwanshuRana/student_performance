import pandas as pd
from sklearn.linear_model import LogisticRegression
import pickle

# Load dataset
data = pd.read_csv("student_data.csv")

# Encode categorical features
data['gender'] = data['gender'].map({'Male': 1, 'Female': 0})
data['study_environment'] = data['study_environment'].map({'Good': 1, 'Bad': 0})

# Features and target
X = data[['study_hours', 'attendance', 'previous_marks', 'sleep_hours', 'gender', 'study_environment']]
y = data['result'].map({'Pass': 1, 'Fail': 0})

# Train Logistic Regression model
model = LogisticRegression()
model.fit(X, y)

# Save model
with open("student_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained & saved successfully!")
