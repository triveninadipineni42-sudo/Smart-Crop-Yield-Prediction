
import pandas as pd

df = pd.read_csv("data/smart-crop-yield-cleaned.csv")

print("Dataset shape:", df.shape)

print("\nDataset columns:")
print(df.columns.tolist())

print("\nCrop types:")
print(df["Crop"].unique())

print("\nRegions:")
print(df["Region"].unique())

print("\nSoil types:")
print(df["Soil_Type"].unique())

print("\nYield statistics:")
print(df["Yield_ton_per_ha"].describe())
