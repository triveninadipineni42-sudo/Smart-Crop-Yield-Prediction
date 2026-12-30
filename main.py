
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from xgboost import XGBRegressor
from tensorflow.keras.models import load_model


# ==================================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

# ==================================================
# 2. LOAD TRAINED ML MODELS
# ==================================================

preprocessor = joblib.load(
    BASE_DIR / "crop_yield_preprocessor.joblib"
)

scaler = preprocessor["scaler"]
feature_columns = preprocessor["feature_columns"]

xgb_model = XGBRegressor()

xgb_model.load_model(
    str(BASE_DIR / "xgboost_crop_yield.json")
)

bilstm_model = load_model(
    BASE_DIR / "bilstm_crop_yield.keras"
)


# ==================================================
# 3. CREATE FASTAPI APP
# ==================================================

app = FastAPI(
    title="Smart Crop Yield Prediction API",
    description="Predict crop yield using XGBoost and BiLSTM models.",
    version="0.3.0",
)


# ==================================================
# 4. INPUT SCHEMA: CROP PREDICTION
# ==================================================

class CropInput(BaseModel):
    crop: str
    region: str
    soil_type: str
    soil_ph: float
    rainfall: float
    temperature: float
    humidity: float
    fertilizer: float
    irrigation: str
    pesticides: float
    planting_density: float
    previous_crop: str


# ==================================================
# 6. HOME ENDPOINT
# ==================================================

@app.get("/")
def home():
    return {
        "message": "Smart Crop Yield Prediction API is running!"
    }


# ==================================================
# 7. PREDICT CROP YIELD
# ==================================================

@app.post("/predict")
def predict_crop(data: CropInput):

    try:
        input_df = pd.DataFrame([{
            "Crop": data.crop,
            "Region": data.region,
            "Soil_Type": data.soil_type,
            "Soil_pH": data.soil_ph,
            "Rainfall_mm": data.rainfall,
            "Temperature_C": data.temperature,
            "Humidity_pct": data.humidity,
            "Fertilizer_Used_kg": data.fertilizer,
            "Irrigation": data.irrigation,
            "Pesticides_Used_kg": data.pesticides,
            "Planting_Density": data.planting_density,
            "Previous_Crop": data.previous_crop,
        }])

        # Convert categorical values into encoded columns
        encoded_df = pd.get_dummies(
            input_df,
            dtype=int,
        )

        # Match the columns used during model training
        encoded_df = encoded_df.reindex(
            columns=feature_columns,
            fill_value=0,
        )

        # XGBoost prediction
        xgb_prediction = float(
            xgb_model.predict(encoded_df)[0]
        )

        # BiLSTM prediction
        scaled_input = scaler.transform(encoded_df)

        sequence_input = scaled_input.reshape(
            scaled_input.shape[0],
            scaled_input.shape[1],
            1,
        )

        bilstm_prediction = float(
            bilstm_model.predict(
                sequence_input,
                verbose=0,
            )[0][0]
        )

        return {
            "xgboost_predicted_yield": round(
                xgb_prediction, 2
            ),
            "bilstm_predicted_yield": round(
                bilstm_prediction, 2
            ),
            "note": (
                "These are estimates from the trained models, "
                "not guaranteed real-world harvest results."
            ),
        }

    except Exception as error:
        print("Prediction error:", type(error).__name__, str(error))

        raise HTTPException(
            status_code=500,
            detail="Crop prediction failed. Check the FastAPI terminal.",
        )


# ==================================================
