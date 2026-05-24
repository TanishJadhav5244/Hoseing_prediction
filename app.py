# app.py
from flask import Flask, request, jsonify, render_template_string
import pickle
import numpy as np

app = Flask(__name__)

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

HTML = """
<!DOCTYPE html>
<html>
<head><title>House Price Prediction</title>
<style>
  body { font-family: Arial; max-width: 600px; margin: 50px auto; background: #0f172a; color: #e2e8f0; }
  h1 { color: #a5b4fc; }
  input { width: 100%; padding: 8px; margin: 5px 0 15px; box-sizing: border-box; background: #1e293b; color: #f1f5f9; border: 1px solid #334155; }
  button { background: #6366f1; color: white; padding: 10px 20px; border: none; cursor: pointer; width: 100%; font-size: 16px; }
  .result { margin-top: 20px; padding: 15px; background: #1e293b; border-left: 5px solid #6366f1; font-size: 20px; }
</style>
</head>
<body>
  <h1>🏠 House Price Prediction</h1>
  <form method="POST" action="/predict">
    <label>Median Income:</label><input name="MedInc" value="3.5">
    <label>House Age:</label><input name="HouseAge" value="20">
    <label>Avg Rooms:</label><input name="AveRooms" value="5">
    <label>Avg Bedrooms:</label><input name="AveBedrms" value="1">
    <label>Population:</label><input name="Population" value="1000">
    <label>Avg Occupancy:</label><input name="AveOccup" value="3">
    <label>Latitude:</label><input name="Latitude" value="34.0">
    <label>Longitude:</label><input name="Longitude" value="-118.0">
    <button type="submit">Predict Price</button>
  </form>
  {% if prediction %}
  <div class="result">Predicted Price: <strong>${{ prediction }}K</strong></div>
  {% endif %}
</body>
</html>
"""

@app.route("/")
def home():
    return render_template_string(HTML)

@app.route("/predict", methods=["POST"])
def predict():
    features = [
        float(request.form["MedInc"]),
        float(request.form["HouseAge"]),
        float(request.form["AveRooms"]),
        float(request.form["AveBedrms"]),
        float(request.form["Population"]),
        float(request.form["AveOccup"]),
        float(request.form["Latitude"]),
        float(request.form["Longitude"]),
    ]
    prediction = model.predict([features])[0]
    result = round(prediction * 100, 2)
    return render_template_string(HTML, prediction=result)

if __name__ == "__main__":
    app.run(debug=True, port=5001)