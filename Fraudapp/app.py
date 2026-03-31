from flask import Flask, request, render_template
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("fraud_model.pkl")
features = joblib.load("features.pkl")

@app.route("/")
def home():
    return render_template("index.html", features=features)

@app.route("/predict", methods=["POST"])
def predict():
    input_data = []
    for f in features:
        input_data.append(float(request.form[f]))

    input_array = np.array(input_data).reshape(1, -1)

    prediction = model.predict(input_array)[0]

    if prediction == 1:
        result = "Fraud Transaction"
    else:
        result = "Legitimate Transaction"

    return render_template("index.html", prediction_text=result, features=features)

if __name__ == "__main__":
    app.run()