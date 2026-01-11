"""Compare original and cleaned CSVs."""

import pandas as pd
import sys
from pathlib import Path

if len(sys.argv) < 2:
    print("Usage: python compare_results.py <run_id>")
    sys.exit(1)

run_id = sys.argv[1]

# Load original
original_path = Path("sample_data/sample1.csv")
cleaned_path = Path(f"data/{run_id}/current.csv")

if not original_path.exists():
    print(f"Original file not found: {original_path}")
    sys.exit(1)

if not cleaned_path.exists():
    print(f"Cleaned file not found: {cleaned_path}")
    sys.exit(1)

df_orig = pd.read_csv(original_path)
df_clean = pd.read_csv(cleaned_path)

print("="*80)
print("ORIGINAL CSV")
print("="*80)
print(df_orig.to_string())
print(f"\nRows: {len(df_orig)}, Nulls: {df_orig.isnull().sum().sum()}, Duplicates: {df_orig.duplicated().sum()}")

print("\n" + "="*80)
print("CLEANED CSV")
print("="*80)
print(df_clean.to_string())
print(f"\nRows: {len(df_clean)}, Nulls: {df_clean.isnull().sum().sum()}, Duplicates: {df_clean.duplicated().sum()}")

print("\n" + "="*80)
print("IMPROVEMENTS")
print("="*80)
print(f"Rows: {len(df_orig)} -> {len(df_clean)} (removed {len(df_orig) - len(df_clean)} duplicate)")
print(f"Total nulls: {df_orig.isnull().sum().sum()} -> {df_clean.isnull().sum().sum()}")
print(f"Duplicates: {df_orig.duplicated().sum()} -> {df_clean.duplicated().sum()}")

print(f"\nAge column:")
print(f"  Original: {df_orig['age'].tolist()}")
print(f"  Cleaned:  {df_clean['age'].tolist()}")

if 'salary' in df_orig.columns:
    print(f"\nSalary column:")
    print(f"  Original: {df_orig['salary'].tolist()}")
    print(f"  Cleaned:  {df_clean['salary'].tolist()}")

print(f"\nCleaned file saved at: {cleaned_path.absolute()}")

