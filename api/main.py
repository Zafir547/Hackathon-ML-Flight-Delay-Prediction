from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import numpy as np
import json
import os
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# App Setup
app = FastAPI(
    title="✈️ Flight Delay Prediction API",
    description="Predicts flight delay >15 min. Model trained in Jupyter Notebook.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model Loading
MODEL        = None
SCALER       = None
FEATURE_COLS = None
MODEL_INFO   = {}

AIRLINE_MAP = {
    "AA": 0, "AS": 1, "B6": 2, "DL": 3,
    "F9": 4, "NK": 5, "UA": 6, "WN": 7
}

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "notebooks/models")

@app.on_event("startup")
async def load_model():
    global MODEL, SCALER, FEATURE_COLS, MODEL_INFO
    try:
        MODEL        = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
        SCALER       = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
        FEATURE_COLS = joblib.load(os.path.join(MODEL_DIR, "feature_cols.pkl"))
        with open(os.path.join(MODEL_DIR, "model_info.json")) as f:
            MODEL_INFO = json.load(f)
        logger.info(f"✅ Model loaded: {MODEL_INFO.get('model_name')} | ROC-AUC: {MODEL_INFO.get('roc_auc'):.4f}")
    except FileNotFoundError:
        logger.error("❌ Model files not found! Run the Jupyter Notebook first to train & save the model.")
    except Exception as e:
        logger.error(f"❌ Model load error: {e}")

# Schemas
class FlightInput(BaseModel):
    airline:       str   = Field("AA",   description="Airline code: AA, UA, DL, WN, B6, AS, NK, F9")
    distance:      float = Field(1200,   ge=50,  le=5000, description="Flight distance in miles")
    day_of_week:   int   = Field(3,      ge=0,   le=6,    description="0=Monday … 6=Sunday")
    month:         int   = Field(6,      ge=1,   le=12,   description="Month (1–12)")
    dep_delay:     float = Field(0.0,    description="Departure delay in minutes")
    weather_delay: float = Field(0.0,    ge=0,   description="Weather delay in minutes")
    carrier_delay: float = Field(0.0,    ge=0,   description="Carrier delay in minutes")
    taxi_out:      float = Field(15.0,   ge=0,   description="Taxi-out time in minutes")
    taxi_in:       float = Field(7.0,    ge=0,   description="Taxi-in time in minutes")

    class Config:
        json_schema_extra = {
            "example": {
                "airline": "AA", "distance": 1200, "day_of_week": 3,
                "month": 7, "dep_delay": 45, "weather_delay": 20,
                "carrier_delay": 0, "taxi_out": 25, "taxi_in": 10
            }
        }

class PredictionResponse(BaseModel):
    prediction:        str
    delay_probability: float
    confidence:        str
    model_used:        str
    timestamp:         str
    input_summary:     dict

# Helpers
def build_feature_vector(inp: FlightInput) -> np.ndarray:
    feature_map = {
        "DEP_DELAY":         inp.dep_delay,
        "DISTANCE":          inp.distance,
        "DAY_OF_WEEK":       inp.day_of_week,
        "MONTH":             inp.month,
        "IS_WEEKEND":        int(inp.day_of_week in [5, 6]),
        "IS_HOLIDAY_SEASON": int(inp.month in [6, 7, 11, 12]),
        "DISTANCE_BUCKET":   (1 if inp.distance <= 500  else
                              2 if inp.distance <= 1000 else
                              3 if inp.distance <= 1500 else
                              4 if inp.distance <= 2000 else 5),
        "AIRLINE_CODE":      AIRLINE_MAP.get(inp.airline.upper(), 0),
        "WEATHER_DELAY":     inp.weather_delay,
        "CARRIER_DELAY":     inp.carrier_delay,
        "TAXI_OUT":          inp.taxi_out,
        "TAXI_IN":           inp.taxi_in,
    }
    return np.array([[feature_map.get(col, 0) for col in FEATURE_COLS]])

# In-memory inference log (last 1000 predictions)
_inference_log: list[dict] = []

def log_request(inp: FlightInput, prediction: str, probability: float):
    _inference_log.append({
        "timestamp":   datetime.now().isoformat(),
        "airline":     inp.airline,
        "distance":    inp.distance,
        "dep_delay":   inp.dep_delay,
        "prediction":  prediction,
        "probability": probability,
    })
    if len(_inference_log) > 1000:
        _inference_log.pop(0)

# Endpoints
@app.get("/", tags=["Info"])
def root():
    return {
        "message": "✈️ Flight Delay Prediction API",
        "model_loaded": MODEL is not None,
        "endpoints": {
            "predict":       "POST /predict",
            "batch_predict": "POST /predict/batch",
            "health":        "GET  /health",
            "model_info":    "GET  /model-info",
            "logs":          "GET  /inference-logs",
            "swagger":       "GET  /docs",
        }
    }

@app.get("/health", tags=["Info"])
def health():
    return {
        "status":        "healthy" if MODEL is not None else "model_not_loaded",
        "model":         MODEL_INFO.get("model_name", "not loaded"),
        "roc_auc":       MODEL_INFO.get("roc_auc", 0),
        "timestamp":     datetime.now().isoformat(),
    }

@app.get("/model-info", tags=["Info"])
def model_info():
    if not MODEL_INFO:
        raise HTTPException(status_code=503, detail="Model not loaded. Run Jupyter Notebook first.")
    return {"model_info": MODEL_INFO, "features": FEATURE_COLS}

@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(flight: FlightInput, background_tasks: BackgroundTasks):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run Jupyter Notebook first.")
    try:
        features = build_feature_vector(flight)
        if MODEL_INFO.get("use_scaled"):
            features = SCALER.transform(features)

        proba      = float(MODEL.predict_proba(features)[0][1])
        prediction = "Delayed" if proba > 0.5 else "On Time"
        confidence = ("High"   if abs(proba - 0.5) > 0.3 else
                      "Medium" if abs(proba - 0.5) > 0.15 else "Low")

        background_tasks.add_task(log_request, flight, prediction, proba)

        return PredictionResponse(
            prediction=prediction,
            delay_probability=round(proba, 4),
            confidence=confidence,
            model_used=MODEL_INFO.get("model_name", "unknown"),
            timestamp=datetime.now().isoformat(),
            input_summary={
                "airline":    flight.airline,
                "distance":   flight.distance,
                "day":        flight.day_of_week,
                "dep_delay":  flight.dep_delay,
            }
        )
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/batch", tags=["Prediction"])
def batch_predict(flights: list[FlightInput]):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    results = []
    for flight in flights:
        try:
            features = build_feature_vector(flight)
            if MODEL_INFO.get("use_scaled"):
                features = SCALER.transform(features)
            proba = float(MODEL.predict_proba(features)[0][1])
            results.append({
                "airline":           flight.airline,
                "distance":          flight.distance,
                "delay_probability": round(proba, 4),
                "prediction":        "Delayed" if proba > 0.5 else "On Time",
            })
        except Exception as e:
            results.append({"error": str(e)})
    return {"predictions": results, "total": len(results)}


@app.get("/inference-logs", tags=["Monitoring"])
def get_logs():
    total   = len(_inference_log)
    delayed = sum(1 for l in _inference_log if l["prediction"] == "Delayed")
    return {
        "total_predictions": total,
        "delayed":           delayed,
        "on_time":           total - delayed,
        "delay_rate":        round(delayed / total, 3) if total > 0 else 0,
        "recent_10":         _inference_log[-10:],
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
