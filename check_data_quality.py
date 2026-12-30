
import pandas as pd

# Load the dataset
df = pd.read_csv("data/smart-crop-yield-prediction.csv")

# 1. Check data types
print("\n--- DATA TYPES ---")
print(df.dtypes)

# 2. Check missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# 3. Check duplicate rows
print("\n--- DUPLICATE ROWS ---")
print(df.duplicated().sum())

# 4. Check numerical statistics
print("\n--- NUMERICAL SUMMARY ---")
print(df.describe())

# 5. Check categorical values
print("\n--- CATEGORICAL COLUMNS ---")
for column in df.select_dtypes(include="object").columns:
    print(f"\n{column}:")
    print(df[column].value_counts(dropna=False))
