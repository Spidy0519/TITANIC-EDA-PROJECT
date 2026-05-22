# ============================================================
#  PHASE 1 — Load & Explore the Titanic Dataset
#  Run this file in Jupyter Notebook or Google Colab
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Jupyter-ல plots inline show ஆக
# %matplotlib inline   ← Jupyter-ல uncommment பண்ணு

sns.set_theme(style="whitegrid")

# ── 1. Load Dataset ──────────────────────────────────────────
# Method 1: seaborn built-in (easiest!)
df = sns.load_dataset("titanic")

# Method 2: CSV file இருந்தா
# df = pd.read_csv("titanic.csv")

print("✅ Dataset loaded!")
print(f"   Rows    : {df.shape[0]}")
print(f"   Columns : {df.shape[1]}")

# ── 2. First Look ─────────────────────────────────────────────
print("\n─── First 5 rows ───")
print(df.head())

print("\n─── Last 5 rows ───")
print(df.tail())

# ── 3. Data Types & Null Count ────────────────────────────────
print("\n─── Column Info ───")
df.info()

# ── 4. Summary Statistics ─────────────────────────────────────
print("\n─── Numeric columns summary ───")
print(df.describe())

print("\n─── Text columns summary ───")
print(df.describe(include='object'))

# ── 5. Column Names & Unique Values ───────────────────────────
print("\n─── All column names ───")
print(df.columns.tolist())

print("\n─── Survived count ───")
print(df['survived'].value_counts())
print(f"\nSurvival rate: {df['survived'].mean()*100:.1f}%")

print("\n─── Gender split ───")
print(df['sex'].value_counts())

print("\n─── Passenger class split ───")
print(df['pclass'].value_counts().sort_index())

print("\n─── Embarked port ───")
print(df['embarked'].value_counts())

# ── 6. Missing Values Summary ─────────────────────────────────
print("\n─── Missing values per column ───")
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing Count': missing,
    'Missing %': missing_pct.round(2)
})
print(missing_df[missing_df['Missing Count'] > 0])
