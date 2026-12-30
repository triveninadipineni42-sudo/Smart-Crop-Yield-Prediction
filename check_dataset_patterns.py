
import pandas as pd

df = pd.read_csv("data/smart-crop-yield-cleaned.csv")

# Check how yield changes with fertilizer
df["yield_per_fertilizer"] = (
    df["Yield_ton_per_ha"] / df["Fertilizer_Used_kg"]
)

print("First 10 records:")
print(
    df[
        ["Fertilizer_Used_kg", "Rainfall_mm",
         "Temperature_C", "Yield_ton_per_ha",
         "yield_per_fertilizer"]
    ].head(10).round(4)
)

print("\nYield per fertilizer statistics:")
print(df["yield_per_fertilizer"].describe().round(4))

print("\nCorrelation of numerical features with yield:")
print(
    df.select_dtypes(include="number")
      .corr()["Yield_ton_per_ha"]
      .sort_values(ascending=False)
      .round(4)
)
