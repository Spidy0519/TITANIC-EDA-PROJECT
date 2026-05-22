# ============================================================
#  PHASE 4 — Visualizations (compatible with seaborn 0.11+)
#  All charts are saved as PNG files in the same folder
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

# seaborn version check — pick right param name
import seaborn as _sns
_ver = tuple(int(x) for x in _sns.__version__.split(".")[:2])
_ci_param = {"errorbar": None} if _ver >= (0, 12) else {"ci": None}

# Load data
try:
    df = pd.read_csv("titanic_cleaned.csv")
    print("Loaded cleaned dataset")
except FileNotFoundError:
    df = sns.load_dataset("titanic")
    df['age']      = df['age'].fillna(df['age'].median())
    df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
    df = df.drop(columns=['deck'], errors='ignore')
    print("Loaded and cleaned raw dataset")

df['age_group'] = pd.cut(df['age'], bins=[0, 12, 18, 35, 60, 100],
                          labels=['Child', 'Teen', 'Young Adult', 'Adult', 'Senior'])

# ── Chart 1: Survival Count ───────────────────────────────────
plt.figure(figsize=(6, 4))
ax = sns.countplot(x='survived', data=df, palette=["#e74c3c", "#2ecc71"])
ax.set_xticks([0, 1])
ax.set_xticklabels(['Did not survive (0)', 'Survived (1)'])
plt.title("Overall survival count")
plt.ylabel("Number of passengers")
plt.xlabel("")
for p in ax.patches:
    ax.annotate(f'{int(p.get_height())}',
                (p.get_x() + p.get_width() / 2, p.get_height()),
                ha='center', va='bottom', fontsize=11)
plt.tight_layout()
plt.savefig("chart1_survival_count.png", dpi=150)
plt.show()
print("Saved: chart1_survival_count.png")

# ── Chart 2: Survival by Gender ───────────────────────────────
plt.figure(figsize=(6, 4))
sns.barplot(x='sex', y='survived', data=df,
            palette=["#3498db", "#e91e8c"], **_ci_param)
plt.title("Survival rate by gender")
plt.ylabel("Survival rate (0 to 1)")
plt.xlabel("Gender")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("chart2_survival_by_gender.png", dpi=150)
plt.show()
print("Saved: chart2_survival_by_gender.png")

# ── Chart 3: Survival by Passenger Class ─────────────────────
plt.figure(figsize=(6, 4))
sns.barplot(x='pclass', y='survived', data=df,
            palette=["#1a5e9e", "#3a8fd1", "#a8d1f5"], **_ci_param)
plt.title("Survival rate by passenger class")
plt.ylabel("Survival rate")
plt.xlabel("Class (1 = First, 2 = Second, 3 = Third)")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("chart3_survival_by_class.png", dpi=150)
plt.show()
print("Saved: chart3_survival_by_class.png")

# ── Chart 4: Age Distribution ─────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

sns.histplot(df['age'], bins=30, kde=True, ax=axes[0], color="#9b59b6")
axes[0].set_title("Age distribution (histogram)")
axes[0].set_xlabel("Age")

sns.boxplot(x='survived', y='age', data=df,
            palette=["#e74c3c", "#2ecc71"], ax=axes[1])
axes[1].set_xticks([0, 1])
axes[1].set_xticklabels(['Did not survive', 'Survived'])
axes[1].set_title("Age vs survival (box plot)")

plt.tight_layout()
plt.savefig("chart4_age_distribution.png", dpi=150)
plt.show()
print("Saved: chart4_age_distribution.png")

# ── Chart 5: Fare Distribution ────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

sns.histplot(df['fare'], bins=40, kde=True, ax=axes[0], color="#e67e22")
axes[0].set_title("Fare distribution")
axes[0].set_xlabel("Fare")

sns.boxplot(x='pclass', y='fare', data=df,
            palette=["#f0a500", "#f0c060", "#f0d9a0"], ax=axes[1])
axes[1].set_title("Fare by passenger class")
axes[1].set_xlabel("Class")

plt.tight_layout()
plt.savefig("chart5_fare_distribution.png", dpi=150)
plt.show()
print("Saved: chart5_fare_distribution.png")

# ── Chart 6: Survival by Gender x Class ──────────────────────
plt.figure(figsize=(8, 5))
sns.barplot(x='pclass', y='survived', hue='sex', data=df,
            palette=["#3498db", "#e91e8c"], **_ci_param)
plt.title("Survival rate by class and gender")
plt.ylabel("Survival rate")
plt.xlabel("Passenger class")
plt.legend(title="Gender")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("chart6_gender_class_survival.png", dpi=150)
plt.show()
print("Saved: chart6_gender_class_survival.png")

# ── Chart 7: Embarkation Port ─────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

sns.countplot(x='embarked', data=df, palette="Set2", ax=axes[0])
axes[0].set_title("Passengers per port")
axes[0].set_xlabel("Port (C=Cherbourg  Q=Queenstown  S=Southampton)")

sns.barplot(x='embarked', y='survived', data=df,
            palette="Set2", ax=axes[1], **_ci_param)
axes[1].set_title("Survival rate per port")
axes[1].set_xlabel("Port")
axes[1].set_ylim(0, 1)

plt.tight_layout()
plt.savefig("chart7_embarkation.png", dpi=150)
plt.show()
print("Saved: chart7_embarkation.png")

# ── Chart 8: Age Group Survival ───────────────────────────────
plt.figure(figsize=(8, 4))
order = ['Child', 'Teen', 'Young Adult', 'Adult', 'Senior']
sns.barplot(x='age_group', y='survived', data=df,
            palette="viridis", order=order, **_ci_param)
plt.title("Survival rate by age group")
plt.ylabel("Survival rate")
plt.xlabel("Age group")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("chart8_age_group_survival.png", dpi=150)
plt.show()
print("Saved: chart8_age_group_survival.png")

# ── Chart 9: Correlation Heatmap ─────────────────────────────
plt.figure(figsize=(8, 6))
numeric_df = df.select_dtypes(include='number')
corr = numeric_df.corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, square=True, linewidths=0.5)
plt.title("Correlation heatmap")
plt.tight_layout()
plt.savefig("chart9_correlation_heatmap.png", dpi=150)
plt.show()
print("Saved: chart9_correlation_heatmap.png")

# ── Chart 10: Pairplot ────────────────────────────────────────
pair_df = df[['survived', 'age', 'fare', 'pclass']].dropna().copy()
pair_df['survived_label'] = pair_df['survived'].map({0: 'No', 1: 'Yes'})
g = sns.pairplot(pair_df, hue='survived_label',
                 vars=['age', 'fare', 'pclass'],
                 palette={"No": "#e74c3c", "Yes": "#2ecc71"},
                 plot_kws={'alpha': 0.5})
g.figure.suptitle("Pairplot: Age, Fare, Class vs Survival", y=1.02)
plt.savefig("chart10_pairplot.png", dpi=150, bbox_inches='tight')
plt.show()
print("Saved: chart10_pairplot.png")

print("\nAll 10 charts saved successfully!")
