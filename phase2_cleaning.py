# ============================================================
#  PHASE 2 — Missing Values & Data Cleaning
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

df = sns.load_dataset("titanic")
print("Dataset loaded. Shape:", df.shape)

# ── 1. Find Missing Values ────────────────────────────────────
print("\n─── Missing values ───")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Count': missing, 'Percent %': missing_pct})
print(missing_df[missing_df['Count'] > 0])

# ── 2. Visualize Missing Values ───────────────────────────────
plt.figure(figsize=(8, 4))
missing_cols = missing[missing > 0]
colors = ["#e07b6a"] * len(missing_cols)
sns.barplot(x=missing_cols.index, y=missing_cols.values, palette=colors)
plt.title("Missing value count per column")
plt.ylabel("Missing count")
plt.xlabel("Column")
plt.tight_layout()
plt.savefig("missing_values_chart.png", dpi=150)
plt.show()
print("Chart saved: missing_values_chart.png")

# ── 3. Fix Age Column (177 missing) ───────────────────────────
print(f"\n'age' missing before: {df['age'].isnull().sum()}")

# Strategy: fill with median age
median_age = df['age'].median()
df['age'] = df['age'].fillna(median_age)

print(f"'age' missing after : {df['age'].isnull().sum()}")
print(f"Filled with median age: {median_age:.1f} years")

# ── 4. Fix Embarked Column (2 missing) ────────────────────────
print(f"\n'embarked' missing before: {df['embarked'].isnull().sum()}")

# Strategy: fill with most common port (mode)
most_common_port = df['embarked'].mode()[0]
df['embarked'] = df['embarked'].fillna(most_common_port)

print(f"'embarked' missing after : {df['embarked'].isnull().sum()}")
print(f"Filled with mode: '{most_common_port}'")

# ── 5. Drop Columns with Too Many Missing ─────────────────────
print(f"\n'deck' missing: {df['deck'].isnull().sum()} ({df['deck'].isnull().mean()*100:.1f}%)")
print("Dropping 'deck' column — too many missing values (>75%)")
df = df.drop(columns=['deck'])

# ── 6. Remove Duplicate Rows ──────────────────────────────────
duplicates = df.duplicated().sum()
print(f"\nDuplicate rows: {duplicates}")
if duplicates > 0:
    df = df.drop_duplicates()
    print(f"Removed {duplicates} duplicates")
else:
    print("No duplicates found!")

# ── 7. Final Check ────────────────────────────────────────────
print("\n─── After cleaning — missing values ───")
remaining = df.isnull().sum()
print(remaining[remaining > 0] if remaining.sum() > 0 else "No missing values!")

print(f"\nFinal dataset shape: {df.shape}")

# ── 8. Save Cleaned Dataset ───────────────────────────────────
df.to_csv("titanic_cleaned.csv", index=False)
print("\n✅ Cleaned dataset saved: titanic_cleaned.csv")
