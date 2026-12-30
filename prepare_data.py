
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load the cleaned dataset
df = pd.read_csv("data/smart-crop-yield-cleaned.csv")

# 2. Separate features and target
X = df.drop(columns=["Yield_ton_per_ha"])
y = df["Yield_ton_per_ha"]

# 3. Convert categorical features into numerical columns
X = pd.get_dummies(X, dtype=int)

# 4. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# 5. Display the results
print("Original dataset:", df.shape)
print("Features after encoding:", X.shape)

print("\nTraining features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target:", y_train.shape)
print("Testing target:", y_test.shape)

print("\nData preparation completed!")
