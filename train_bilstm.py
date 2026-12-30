
import pandas as pd
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load the existing cleaned dataset
df = pd.read_csv("data/smart-crop-yield-cleaned.csv")

# 2. Separate features and target
X = df.drop(columns=["Yield_ton_per_ha"])
y = df["Yield_ton_per_ha"]

# 3. Encode categorical columns
X = pd.get_dummies(X, dtype=int)

# 4. Split data before scaling
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 5. Scale features using training data only
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Reshape features for the BiLSTM
# Each row is treated as one sample with feature positions as steps.
X_train_seq = X_train_scaled.reshape(
    X_train_scaled.shape[0], X_train_scaled.shape[1], 1
)
X_test_seq = X_test_scaled.reshape(
    X_test_scaled.shape[0], X_test_scaled.shape[1], 1
)

# 7. Build the BiLSTM regression model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train_seq.shape[1], 1)),
    tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(32)
    ),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1)
])

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

# 8. Train the model
model.fit(
    X_train_seq,
    y_train.to_numpy(),
    epochs=30,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# 9. Evaluate on the held-out test set
predictions = model.predict(X_test_seq, verbose=0).flatten()

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nBiLSTM Test Results")
print(f"MAE:  {mae:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R2:   {r2:.4f}")

# 10. Save the model
model.save("bilstm_crop_yield.keras")
print("\nModel saved as bilstm_crop_yield.keras")
