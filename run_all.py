# ============================================================
#  RUN ALL PHASES -- Titanic EDA Project
#  python run_all.py
# ============================================================

import sys

def run_phase(filename, label):
    print("\n" + "=" * 50)
    print(f"  {label}")
    print("=" * 50)
    try:
        with open(filename, encoding="utf-8") as f:
            exec(f.read(), {"__name__": "__main__"})
    except Exception as e:
        print(f"ERROR in {filename}: {e}")
        sys.exit(1)

run_phase("phase1_load_explore.py", "[ Phase 1 ] Loading & exploring dataset...")
run_phase("phase2_cleaning.py",     "[ Phase 2 ] Cleaning missing values...")
run_phase("phase3_statistics.py",   "[ Phase 3 ] Statistical analysis...")
run_phase("phase4_visualizations.py","[ Phase 4 ] Generating all charts...")
run_phase("phase5_report.py",       "[ Phase 5 ] Building final report...")

print("\n" + "=" * 50)
print("  ALL DONE!")
print("  Check EDA_Report.txt and PNG chart files.")
print("=" * 50)
