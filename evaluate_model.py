
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# Load data
df = pd.read_csv("data/smart-crop-yield-cleaned.csv")

X = pd.get_dummies(
    df.drop(columns=["Yield_ton_per_ha"]),
    dtype=int
)
y = df["Yield_ton_per_ha"]

# Use the same split as before
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Load trained model
model = XGBRegressor()
model.load_model("xgboost_crop_yield.json")

# Predict test records
y_pred = model.predict(X_test)

# Print evaluation metrics
print("MAE:", round(mean_absolute_error(y_test, y_pred), 3))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 3))
print("R2:", round(r2_score(y_test, y_pred), 4))

# Plot actual versus predicted yield
plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred, alpha=0.5)

# Ideal prediction line
minimum = min(y_test.min(), y_pred.min())
maximum = max(y_test.max(), y_pred.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual Yield")
plt.ylabel("Predicted Yield")
plt.title("Actual vs Predicted Crop Yield")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)
plt.show()
