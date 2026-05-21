import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
import numpy as np
import pickle
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "weather_model.pkl"

# Start MLflow Experiment
mlflow.set_experiment("Weather_Prediction_Experiment")

with mlflow.start_run():
    # Mock Data: [Humidity, Wind_Speed] -> Target: Temperature
    X = np.array([[80, 15], [60, 10], [45, 5], [90, 20], [30, 2]])
    y = np.array([22, 28, 33, 19, 36])
    
    # Train Model
    model = LinearRegression()
    model.fit(X, y)
    
    # Log Parameters and Metrics
    mlflow.log_param("model_type", "LinearRegression")
    mse = float(np.mean((model.predict(X) - y) ** 2))
    mlflow.log_metric("MSE", mse)
    
    # Ensure the local model directory exists before saving the trained model.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Save model locally for the FastAPI app
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
        
    # Log model to MLflow dashboard
    mlflow.sklearn.log_model(model, "model")
    print(f"Model trained successfully. MSE: {mse}")
