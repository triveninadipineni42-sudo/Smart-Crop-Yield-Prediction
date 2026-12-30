
import pandas as pd
from xgboost import XGBRegressor

# Load the cleaned dataset
df = pd.read_csv("data/smart-crop-yield-cleaned.csv")

# Separate features and target
X = df.drop(columns=["Yield_ton_per_ha"])
y = df["Yield_ton_per_ha"]

# Encode categorical columns
X = pd.get_dummies(X, dtype=int)

# Load the saved XGBoost model
model = XGBRegressor()
model.load_model("xgboost_crop_yield.json")

# Get feature importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

# Sort from highest to lowest
importance = importance.sort_values(
    by="Importance", ascending=False
)

print("\n--- TOP 10 IMPORTANT FEATURES ---")
print(importance.head(10).to_string(index=False))

# Save results
importance.to_csv("feature_importance.csv", index=False)

print("\nSaved feature importance to feature_importance.csv")
