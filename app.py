from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import joblib
import random

app = Flask(__name__)

# Load the trained model and scaler
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")

#load dataset for sample generation
df = pd.read_csv("creditcard.csv")
X = df.drop('Class', axis=1)

@app.route('/')
def home():
    return render_template('index.html', sample_columns=X.columns)

@app.route("/predict", methods=["POST"])
def predict():

    # Get values from form
    input_values = []

    for col in X.columns:
        value = float(request.form[col])
        input_values.append(value)

    input_array = np.array(input_values).reshape(1, -1)

    scaled_input = scaler.transform(input_array)
    prediction = model.predict(scaled_input)
    probability = model.predict_proba(scaled_input)[0][1] * 100

    if prediction[0] == 1:
        result = f"Fraud Transaction ({probability:.2f}% Risk)"
    else:
        result = f"Genuine Transaction ({100 - probability:.2f}% Safe)"

    return render_template(
    "index.html",
    prediction_text=result,
    sample_values=input_values,
    sample_columns=X.columns
)

if __name__ == "__main__":
    app.run(debug=True,port=5000)