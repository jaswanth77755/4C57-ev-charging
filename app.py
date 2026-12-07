from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
from feature_store import engineer_features
import pandas as pd

app = FastAPI(title="EV Charging Hub Overload Predictor")

model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")

class EVRequest(BaseModel):
    active_chargers: int = Field(..., ge=2, le=24)
    mean_charging_power: float
    queued_vehicles: int
    ambient_temperature: float
    transformer_load: float
    cooling_efficiency: float = Field(..., ge=45, le=100)
    solar_contribution: float
    peak_tariff_period: int

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: EVRequest):
    df_single = pd.DataFrame([data.dict()])
    df_feat = engineer_features(df_single)
    feature_cols = ['active_chargers', 'mean_charging_power', 'queued_vehicles', 
                    'ambient_temperature', 'transformer_load', 'cooling_efficiency', 
                    'solar_contribution', 'peak_tariff_period', 'power_load_interaction', 'thermal_stress_index']
    X = df_feat[feature_cols]
    
    scaled = scaler.transform(X)
    pred = model.predict(scaled)[0]
    
    return {
        "prediction_code": int(pred),
        "result": "Curtailment Required" if pred == 1 else "Normal Operation"
    }
