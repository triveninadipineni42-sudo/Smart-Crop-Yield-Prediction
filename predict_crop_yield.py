
import pandas as pd
from xgboost import XGBRegressor

# Load the cleaned dataset to recover feature columns
df = pd.read_csv("data/smart-crop-yield-cleaned.csv")

X = pd.get_dummies(
    df.drop(columns=["Yield_ton_per_ha"]),
    dtype=int
)

# Load the saved model
model = XGBRegressor()
model.load_model("xgboost_crop_yield.json")

# Enter example crop conditions
new_crop = pd.DataFrame([{
    "Crop": "Rice",
    "Region": "North",
    "Soil_Type": "Clay",
    "Soil_pH": 6.5,
    "Rainfall_mm": 1200.0,
    "Temperature_C": 25.0,
    "Humidity_pct": 70.0,
    "Fertilizer_Used_kg": 180.0,
    "Irrigation": "Flood",
    "Pesticides_Used_kg": 5.0,
    "Planting_Density": 30.0,
    "Previous_Crop": "Maize"
}])

# Apply the same encoding used during training
new_crop_encoded = pd.get_dummies(new_crop, dtype=int)
new_crop_encoded = new_crop_encoded.reindex(
    columns=X.columns,
    fill_value=0
)

# Predict
predicted_yield = model.predict(new_crop_encoded)[0]

print("Crop:", new_crop.loc[0, "Crop"])
print("Predicted yield:", round(float(predicted_yield), 2))
print("Dataset yield unit: ton per hectare")
