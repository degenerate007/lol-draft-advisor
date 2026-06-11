# paste this as check_features.py in project root
import pandas as pd

df = pd.read_csv("data/processed/features.csv")

print(f"Shape: {df.shape}")
print(f"\nTarget distribution:")
print(df["blue_win"].value_counts())
print(f"Blue win rate: {df['blue_win'].mean():.3f}")

print(f"\nMissing values:")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.any() else "None — clean!")

print(f"\nSample of features:")
print(df.head(3).T)

print(f"\nFeature columns:")
for col in df.columns:
    print(f"  {col}")