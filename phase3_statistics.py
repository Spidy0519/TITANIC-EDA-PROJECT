# ============================================================
#  PHASE 3 — Statistical Analysis
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

# Load cleaned data (or raw if phase2 not run)
try:
    df = pd.read_csv("titanic_cleaned.csv")
    print("Loaded cleaned dataset")
except FileNotFoundError:
    df = sns.load_dataset("titanic")
    df['age'] = df['age'].fillna(df['age'].median())
    df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
    df = df.drop(columns=['deck'], errors='ignore')
    print("Loaded and cleaned raw dataset")

print("Shape:", df.shape)

# ── 1. Univariate Analysis — Single Column ────────────────────
print("\n─── Age statistics ───")
print(f"  Mean   : {df['age'].mean():.2f}")
print(f"  Median : {df['age'].median():.2f}")
print(f"  Std Dev: {df['age'].std():.2f}")
print(f"  Min    : {df['age'].min():.0f}")
print(f"  Max    : {df['age'].max():.0f}")

print("\n─── Fare statistics ───")
print(f"  Mean   : {df['fare'].mean():.2f}")
print(f"  Median : {df['fare'].median():.2f}")
print(f"  Std Dev: {df['fare'].std():.2f}")

# ── 2. Survival Rate by Category ─────────────────────────────
print("\n─── Survival rate by gender ───")
gender_survival = df.groupby('sex')['survived'].mean() * 100
print(gender_survival.round(1).to_string())
# Key insight: Women had ~74% survival, men ~19%

print("\n─── Survival rate by passenger class ───")
class_survival = df.groupby('pclass')['survived'].mean() * 100
print(class_survival.round(1).to_string())
# Key insight: 1st class 63%, 2nd 47%, 3rd 24%

print("\n─── Survival rate by embarkation port ───")
port_survival = df.groupby('embarked')['survived'].mean() * 100
print(port_survival.round(1).to_string())

# ── 3. Age Groups Analysis ────────────────────────────────────
df['age_group'] = pd.cut(
    df['age'],
    bins=[0, 12, 18, 35, 60, 100],
    labels=['Child', 'Teen', 'Young Adult', 'Adult', 'Senior']
)

print("\n─── Survival rate by age group ───")
age_group_survival = df.groupby('age_group', observed=True)['survived'].mean() * 100
print(age_group_survival.round(1).to_string())

# ── 4. Crosstab — Gender × Class Survival ────────────────────
print("\n─── Crosstab: Sex vs Pclass survival ───")
ct = pd.crosstab(df['sex'], df['pclass'],
                 values=df['survived'], aggfunc='mean')
print((ct * 100).round(1))

# ── 5. Correlation Matrix ─────────────────────────────────────
print("\n─── Correlation with 'survived' ───")
numeric_df = df.select_dtypes(include='number')
corr_with_survived = numeric_df.corr()['survived'].sort_values(ascending=False)
print(corr_with_survived.round(3))
# Negative correlation with pclass: higher class number = lower survival

# ── 6. Full Correlation Heatmap ───────────────────────────────
plt.figure(figsize=(8, 6))
corr_matrix = numeric_df.corr()
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    square=True,
    linewidths=0.5
)
plt.title("Correlation heatmap — Titanic dataset")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
plt.show()
print("Chart saved: correlation_heatmap.png")
