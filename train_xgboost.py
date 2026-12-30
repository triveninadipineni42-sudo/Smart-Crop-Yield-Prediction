
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
import numpy as np

# 1. Load the cleaned dataset
df = pd.read_csv("data/smart-crop-yield-cleaned.csv")

# 2. Separate inputs and target
X = df.drop(columns=["Yield_ton_per_ha"])
y = df["Yield_ton_per_ha"]

# 3. Convert categorical columns into numerical columns
X = pd.get_dummies(X, dtype=int)

# 4. Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 5. Create the model
model = XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    objective="reg:squarederror",
    random_state=42
)

# 6. Train the model
model.fit(X_train, y_train)

# 7. Predict crop yield for test records
y_pred = model.predict(X_test)

# 8. Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n--- XGBOOST MODEL RESULTS ---")
print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.4f}")

# 9. Compare actual and predicted values
results = pd.DataFrame({
    "Actual_Yield": y_test.to_numpy(),
    "Predicted_Yield": y_pred
})

print("\n--- FIRST 10 PREDICTIONS ---")
print(results.head(10).round(2))

# 10. Save the trained model
model.save_model("xgboost_crop_yield.json")

print("\nModel saved as xgboost_crop_yield.json")
