
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load your existing cleaned dataset
df = pd.read_csv("data/smart-crop-yield-cleaned.csv")

X = df.drop(columns=["Yield_ton_per_ha"])
y = df["Yield_ton_per_ha"]

# 2. Convert categorical columns into numerical columns
X = pd.get_dummies(X, dtype=int)

# Save the exact feature order for future predictions
feature_columns = list(X.columns)

# 3. Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 4. Train XGBoost
print("\nTraining XGBoost...")

xgb_model = XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    objective="reg:squarederror",
    random_state=42
)

xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)

# 5. Prepare scaled data for BiLSTM
print("Preparing BiLSTM data...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Reshape features for the experimental BiLSTM
X_train_seq = X_train_scaled.reshape(
    X_train_scaled.shape[0],
    X_train_scaled.shape[1],
    1
)

X_test_seq = X_test_scaled.reshape(
    X_test_scaled.shape[0],
    X_test_scaled.shape[1],
    1
)

# 6. Train BiLSTM
print("Training BiLSTM...")

tf.keras.utils.set_random_seed(42)

bilstm_model = tf.keras.Sequential([
    tf.keras.layers.Input(
        shape=(X_train_seq.shape[1], 1)
    ),
    tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(32)
    ),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1)
])

bilstm_model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

bilstm_model.fit(
    X_train_seq,
    y_train.to_numpy(),
    epochs=30,
    batch_size=32,
    validation_split=0.2,
    verbose=0
)

bilstm_pred = bilstm_model.predict(
    X_test_seq, verbose=0
).flatten()

# 7. Evaluate both models
def get_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted)
    }

results = pd.DataFrame({
    "XGBoost": get_metrics(y_test, xgb_pred),
    "BiLSTM": get_metrics(y_test, bilstm_pred)
}).T

print("\n===== XGBoost vs BiLSTM =====")
print(results.round(4))

# 8. Save comparison results
results.to_csv(
    "xgboost_bilstm_comparison.csv",
    index_label="Model"
)

# 9. Save trained models
xgb_model.save_model("xgboost_crop_yield.json")
bilstm_model.save("bilstm_crop_yield.keras")

# 10. Save preprocessing information
joblib.dump(
    {
        "scaler": scaler,
        "feature_columns": feature_columns
    },
    "crop_yield_preprocessor.joblib"
)

print("\nAll files saved successfully!")
print("1. xgboost_crop_yield.json")
print("2. bilstm_crop_yield.keras")
print("3. crop_yield_preprocessor.joblib")
print("4. xgboost_bilstm_comparison.csv")
