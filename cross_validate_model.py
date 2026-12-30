
import pandas as pd
import numpy as np

from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import make_scorer, mean_absolute_error
from xgboost import XGBRegressor

# 1. Load cleaned data
df = pd.read_csv("data/smart-crop-yield-cleaned.csv")

X = df.drop(columns=["Yield_ton_per_ha"])
y = df["Yield_ton_per_ha"]

# 2. Encode categorical features
X = pd.get_dummies(X, dtype=int)

# 3. Define XGBoost model
model = XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    objective="reg:squarederror",
    random_state=42
)

# 4. Five-fold cross-validation
cv = KFold(n_splits=5, shuffle=True, random_state=42)

scores = cross_validate(
    model,
    X,
    y,
    cv=cv,
    scoring={
        "mae": "neg_mean_absolute_error",
        "r2": "r2"
    },
    n_jobs=1
)

# 5. Display each fold's results
mae_scores = -scores["test_mae"]
r2_scores = scores["test_r2"]

print("MAE for each fold:", np.round(mae_scores, 3))
print("R2 for each fold:", np.round(r2_scores, 4))

print("\nAverage MAE:", round(mae_scores.mean(), 3))
print("Average R2:", round(r2_scores.mean(), 4))
print("R2 standard deviation:", round(r2_scores.std(), 4))
