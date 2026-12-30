
import pandas as pd

# Load the original dataset
df = pd.read_csv("data/smart-crop-yield-prediction.csv")

print("Before cleaning:")
print(df.isnull().sum())

# Handle missing categorical values
df["Irrigation"] = df["Irrigation"].fillna("Unknown")
df["Previous_Crop"] = df["Previous_Crop"].fillna("Unknown")

# Check missing values after cleaning
print("\nAfter cleaning:")
print(df.isnull().sum())

# Save the cleaned dataset
df.to_csv("data/smart-crop-yield-cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")
print("Dataset shape:", df.shape)
