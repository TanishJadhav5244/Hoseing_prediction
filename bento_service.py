# bento_service.py
import bentoml
import pickle
import numpy as np
from pydantic import BaseModel

# Load and save model to BentoML store
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Save model into BentoML
saved_model = bentoml.sklearn.save_model("house_price_model", model)
print(f"Model saved to BentoML: {saved_model}")