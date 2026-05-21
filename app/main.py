from fastapi import FastAPI, HTTPException
import pickle
import numpy as np
from pydantic import BaseModel
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "weather_model.pkl"

app = FastAPI(title="Advanced Weather API Service")

# Load the trained ML model
try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
except FileNotFoundError:
    model = None

class PredictionInput(BaseModel):
    humidity: float
    wind_speed: float

@app.get("/")
def home():
    return {"message": "Welcome to the Weather Data & ML Prediction API"}

@app.get("/fetch-weather/{city}")
def fetch_weather(city: str):
    # Mocking a data fetching service from an external Rest API
    mock_database = {
        "kolhapur": {"temperature": 30.5, "humidity": 75, "wind_speed": 12},
        "mumbai": {"temperature": 32.0, "humidity": 85, "wind_speed": 18},
        "pune": {"temperature": 28.5, "humidity": 60, "wind_speed": 10}
    }
    city_lower = city.lower()
    if city_lower in mock_database:
        return {"city": city, "data": mock_database[city_lower]}
    else:
        raise HTTPException(status_code=404, detail="City weather data not found")

@app.post("/predict-temperature")
def predict_temp(data: PredictionInput):
    if not model:
        raise HTTPException(status_code=500, detail="ML Model not trained or found.")
    
    features = np.array([[data.humidity, data.wind_speed]])
    prediction = model.predict(features)
    return {
        "input": {"humidity": data.humidity, "wind_speed": data.wind_speed},
        "predicted_temperature_celsius": round(float(prediction[0]), 2)
    }
