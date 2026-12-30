
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# Load cleaned dataset
df = pd.read_csv("data/smart-crop-yield-cleaned.csv")

target = "Yield_ton_per_ha"

# Model A: use all available input features
X_all = pd.get_dummies(
    df.drop(columns=[target]),
    dtype=int
)

# Model B: remove fertilizer usage
X_without_fertilizer = pd.get_dummies(
    df.drop(columns=[target, "Fertilizer_Used_kg"]),
    dtype=int
)

y = df[target]

# Use the same train/test rows for a fair comparison
X_train_a, X_test_a, y_train, y_test = train_test_split(
    X_all, y, test_size=0.20, random_state=42
)

X_train_b, X_test_b, _, _ = train_test_split(
    X_without_fertilizer, y,
    test_size=0.20, random_state=42
)

def evaluate_model(name, X_train, X_test):
    model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        objective="reg:squarederror",
        random_state=42
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print(f"\n{name}")
    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print("R2 Score:", round(r2, 4))

evaluate_model("Model A: All features", X_train_a, X_test_a)
evaluate_model(
    "Model B: Without fertilizer",
    X_train_b, X_test_b
)
