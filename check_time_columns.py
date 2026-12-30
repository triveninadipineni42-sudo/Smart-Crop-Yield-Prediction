
import pandas as pd

df = pd.read_csv("data/smart-crop-yield-cleaned.csv")

print("All columns:")
for column in df.columns:
    print("-", column)

date_words = ["date", "year", "month", "day", "season", "time"]

time_columns = [
    column for column in df.columns
    if any(word in column.lower() for word in date_words)
]

print("\nPossible time-related columns:", time_columns)

if not time_columns:
    print("No date, year, month, day, season, or time column found.")
