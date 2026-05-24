# bento_runner.py
import bentoml
import numpy as np

@bentoml.service
class HousePriceService:
    def __init__(self):
        self.model = bentoml.sklearn.load_model("house_price_model:latest")

    @bentoml.api
    def predict(self, MedInc: float = 3.5, HouseAge: float = 20.0,
                AveRooms: float = 5.0, AveBedrms: float = 1.0,
                Population: float = 1000.0, AveOccup: float = 3.0,
                Latitude: float = 34.0, Longitude: float = -118.0) -> dict:
        data = [[MedInc, HouseAge, AveRooms, AveBedrms,
                 Population, AveOccup, Latitude, Longitude]]
        prediction = self.model.predict(data)[0]
        return {"predicted_price_K": round(prediction * 100, 2)}