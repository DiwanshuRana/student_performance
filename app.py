from flask import Flask, render_template, request
import pickle
import json
import os

app = Flask(__name__)

# Load ML model
model = pickle.load(open("student_model.pkl", "rb"))

# JSON file path
json_file = "data.json"

# Ensure JSON file exists
if not os.path.exists(json_file):
    with open(json_file, "w") as f:
        json.dump([], f)

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        study_hours = float(request.form['study_hours'])
        attendance = float(request.form['attendance'])
        previous_marks = float(request.form['previous_marks'])
        sleep_hours = float(request.form['sleep_hours'])
        gender = request.form['gender']
        study_environment = request.form['study_environment']
    except ValueError:
        return "Invalid input. Please enter valid numbers."

    # Encode categorical values
    gender_val = 1 if gender.lower() == "male" else 0
    environment_val = 1 if study_environment.lower() == "good" else 0

    # ML prediction
    result = model.predict([[study_hours, attendance, previous_marks, sleep_hours, gender_val, environment_val]])
    prediction = "Pass" if result[0] == 1 else "Fail"

    # Save to JSON
    with open(json_file, "r") as f:
        data = json.load(f)

    record = {
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_marks": previous_marks,
        "sleep_hours": sleep_hours,
        "gender": gender,
        "study_environment": study_environment,
        "prediction": prediction
    }
    data.append(record)

    with open(json_file, "w") as f:
        json.dump(data, f, indent=4)

    return render_template("result.html",
                           study_hours=study_hours,
                           attendance=attendance,
                           previous_marks=previous_marks,
                           gender=gender,
                           sleep_hours=sleep_hours,
                           study_environment=study_environment,
                           prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
