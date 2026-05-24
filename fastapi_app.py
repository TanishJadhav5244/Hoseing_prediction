# fastapi_app.py
from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

app = FastAPI(title="House Price Prediction API")

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

class HouseFeatures(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float

@app.get("/")
def home():
    return {"message": "House Price Prediction API is running!"}

@app.post("/predict")
def predict(features: HouseFeatures):
    data = [[
        features.MedInc, features.HouseAge, features.AveRooms,
        features.AveBedrms, features.Population, features.AveOccup,
        features.Latitude, features.Longitude
    ]]
    prediction = model.predict(data)[0]
    return {
        "predicted_price_K": round(prediction * 100, 2),
        "currency": "USD"
    }