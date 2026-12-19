from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load saved artifacts
model = joblib.load('heart_model.pkl')
scaler = joblib.load('scaler.pkl')
columns = joblib.load('columns.pkl')

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None
    risk = None

    if request.method == 'POST':
        # Collect form inputs
        input_data = {
            'Age': int(request.form['Age']),
            'Sex': request.form['Sex'],
            'ChestPainType': request.form['ChestPainType'],
            'RestingBP': int(request.form['RestingBP']),
            'Cholesterol': int(request.form['Cholesterol']),
            'FastingBS': int(request.form['FastingBS']),
            'RestingECG': request.form['RestingECG'],
            'MaxHR': int(request.form['MaxHR']),
            'ExerciseAngina': request.form['ExerciseAngina'],
            'Oldpeak': float(request.form['Oldpeak']),
            'ST_Slope': request.form['ST_Slope']
        }

        # Convert to DataFrame and one-hot encode
        df_input = pd.DataFrame([input_data])
        df_encoded = pd.get_dummies(df_input)

        # Align columns with training data (fill missing dummy cols with 0)
        df_encoded = df_encoded.reindex(columns=columns, fill_value=0)

        # Scale and predict
        scaled_input = scaler.transform(df_encoded)
        pred = model.predict(scaled_input)[0]
        prob = model.predict_proba(scaled_input)[0][1]

        prediction = "High Risk of Heart Disease" if pred == 1 else "Low Risk (No Heart Disease)"
        risk = round(prob * 100, 1)

    return render_template('index.html', prediction=prediction, risk=risk)

if __name__ == '__main__':
    app.run(debug=True)