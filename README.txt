TITANIC EDA PROJECT — README
==============================
Data Science Internship Project
Exploratory Data Analysis (EDA)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FILES IN THIS PROJECT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
phase1_load_explore.py   → Dataset load, head, info, describe
phase2_cleaning.py       → Missing values, duplicates, clean data
phase3_statistics.py     → Mean, median, correlation, crosstab
phase4_visualizations.py → 10 charts (saved as PNG files)
phase5_report.py         → Final insights & EDA report text
run_all.py               → Run all 5 phases at once

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HOW TO RUN (3 options)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

OPTION 1 — Google Colab (Easiest, No install needed!)
  1. Go to colab.research.google.com
  2. Upload each .py file
  3. Run them one by one

OPTION 2 — Jupyter Notebook (Recommended for learning)
  1. Open terminal in this folder
  2. Run: jupyter notebook
  3. Create new notebook
  4. Copy-paste code from each phase file
  5. Run cell by cell (Shift + Enter)

OPTION 3 — Run all at once in terminal
  1. Install libraries first:
       pip install pandas numpy matplotlib seaborn jupyter
  2. Run:
       python run_all.py

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LIBRARIES USED
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
pandas      → Data tables, loading, cleaning
numpy       → Numerical operations
matplotlib  → Basic chart plotting
seaborn     → Beautiful statistical charts

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHAT YOU WILL LEARN
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Phase 1 → df.head(), df.info(), df.describe()
Phase 2 → isnull(), fillna(), dropna(), drop_duplicates()
Phase 3 → groupby(), crosstab(), corr(), value_counts()
Phase 4 → histplot, boxplot, barplot, heatmap, pairplot
Phase 5 → Summarise insights in a structured report

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DATASET
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Name    : Titanic passenger dataset
Source  : seaborn built-in / Kaggle
Rows    : 891 passengers
Columns : 15 features
Target  : survived (0 = No, 1 = Yes)
