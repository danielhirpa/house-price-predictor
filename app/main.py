from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
HTML_PATH = BASE_DIR / "static" / "index.html"

app = FastAPI(title="House Price Predictor")
model = joblib.load(MODEL_PATH)

class HouseFeatures(BaseModel):
    area_sqft: float = Field(..., gt=100, le=50000)
    bedrooms: int = Field(..., ge=1, le=20)
    location: str = Field(..., min_length=1)

@app.get("/")
def serve_ui():
    return FileResponse(HTML_PATH)

@app.post("/predict")
def predict_price(features: HouseFeatures):
    input_df = pd.DataFrame(
        [
            {
                "area_sqft": features.area_sqft,
                "bedrooms": features.bedrooms,
                "location": features.location.strip(),
            }
        ]
    )
    predicted_price = float(model.predict(input_df)[0])
    return {"predicted_price": round(predicted_price, 2)}