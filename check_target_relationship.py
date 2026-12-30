
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load the cleaned dataset
df = pd.read_csv("data/smart-crop-yield-cleaned.csv")

# 2. Check the target and fertilizer columns
print("Dataset shape:", df.shape)
print("\nTarget column statistics:")
print(df["Yield_ton_per_ha"].describe())

# 3. Calculate correlation
correlation = df[
    ["Fertilizer_Used_kg", "Yield_ton_per_ha"]
].corr()

print("\nFertilizer vs Crop Yield correlation:")
print(correlation)

# 4. Compare fertilizer levels with average yield
df["Fertilizer_Group"] = pd.qcut(
    df["Fertilizer_Used_kg"],
    q=5,
    duplicates="drop"
)

print("\nAverage yield by fertilizer group:")
print(
    df.groupby("Fertilizer_Group", observed=True)[
        "Yield_ton_per_ha"
    ].agg(["count", "mean", "min", "max"]).round(2)
)

# 5. Plot fertilizer against yield
plt.figure(figsize=(8, 5))
plt.scatter(
    df["Fertilizer_Used_kg"],
    df["Yield_ton_per_ha"],
    alpha=0.4
)

plt.xlabel("Fertilizer Used (kg)")
plt.ylabel("Crop Yield (ton per hectare)")
plt.title("Fertilizer Usage vs Crop Yield")
plt.tight_layout()
plt.savefig("fertilizer_vs_yield.png", dpi=150)
plt.show()