
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load the same dataset
df = pd.read_csv("data/smart-crop-yield-cleaned.csv")

X = df.drop(columns=["Yield_ton_per_ha"])
X = pd.get_dummies(X, dtype=int)
y = df["Yield_ton_per_ha"]

# 2. Recreate the same test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 3. Load saved XGBoost model
xgb_model = XGBRegressor()
xgb_model.load_model("xgboost_crop_yield.json")

xgb_predictions = xgb_model.predict(X_test)

# 4. Load saved BiLSTM model and preprocessing
preprocessor = joblib.load("crop_yield_preprocessor.joblib")
scaler = preprocessor["scaler"]
feature_columns = preprocessor["feature_columns"]

X_test = X_test.reindex(columns=feature_columns, fill_value=0)
X_test_scaled = scaler.transform(X_test)

X_test_sequence = X_test_scaled.reshape(
    X_test_scaled.shape[0],
    X_test_scaled.shape[1],
    1
)

bilstm_model = tf.keras.models.load_model("bilstm_crop_yield.keras")
bilstm_predictions = bilstm_model.predict(
    X_test_sequence, verbose=0
).flatten()

# 5. Calculate performance metrics
def evaluate_model(actual, predicted):
    return {
        "R2 Score": r2_score(actual, predicted),
        "R2 Percentage": r2_score(actual, predicted) * 100,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted))
    }

results = pd.DataFrame({
    "XGBoost": evaluate_model(y_test, xgb_predictions),
    "BiLSTM": evaluate_model(y_test, bilstm_predictions)
}).T

print("\n===== FINAL MODEL EVALUATION =====")
print(results.round(4).to_string())

print("\nBest model based on R2:",
      results["R2 Score"].idxmax())

results.to_csv("final_model_evaluation.csv", index_label="Model")
print("\nSaved results to final_model_evaluation.csv")
