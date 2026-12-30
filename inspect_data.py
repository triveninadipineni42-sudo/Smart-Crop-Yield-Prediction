
import pandas as pd

# Load the dataset
df = pd.read_csv("data/smart-crop-yield-prediction.csv")

# Display the first five rows
print(df.head())

# Display all column names
print("\nColumn names:")
print(df.columns.tolist())

# Display the dataset shape
print("\nDataset shape:")
print(df.shape)
