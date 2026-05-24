# bento_run_direct.py
import bentoml
import numpy as np
from http.server import HTTPServer, BaseHTTPRequestHandler
import json

# Load model from BentoML store
model = bentoml.sklearn.load_model("house_price_model:latest")
print("Model loaded from BentoML store successfully!")
print(f"Model type: {type(model)}")

# Test prediction
test_data = [[3.5, 20.0, 5.0, 1.0, 1000.0, 3.0, 34.0, -118.0]]
prediction = model.predict(test_data)[0]
print(f"BentoML Test Prediction: ${round(prediction * 100, 2)}K")

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-type", "application/json")
        self.end_headers()
        result = {"predicted_price_K": round(prediction * 100, 2), "served_by": "BentoML"}
        self.wfile.write(json.dumps(result).encode())
    def log_message(self, format, *args):
        pass

print("BentoML Service running at http://127.0.0.1:3000")
HTTPServer(("127.0.0.1", 3000), Handler).serve_forever()