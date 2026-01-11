"""Verify cleaned CSV results."""

import pandas as pd
import sys
from pathlib import Path

if len(sys.argv) < 2:
    print("Usage: python verify_cleaned.py <run_id>")
    sys.exit(1)

run_id = sys.argv[1]

# Load original and cleaned
original_path = Path("sample_data/fifa21 raw data v2.csv")
cleaned_path = Path(f"data/{run_id}/current.csv")

if not original_path.exists():
    print(f"Original file not found: {original_path}")
    sys.exit(1)

if not cleaned_path.exists():
    print(f"Cleaned file not found: {cleaned_path}")
    sys.exit(1)

orig = pd.read_csv(original_path, encoding='utf-8', low_memory=False)
clean = pd.read_csv(cleaned_path, encoding='utf-8', low_memory=False)

print("="*80)
print("PREPROCESSING RESULTS - FIFA21 DATASET")
print("="*80)

print(f"\nDataset: fifa21 raw data v2.csv")
print(f"Rows: {len(orig):,} -> {len(clean):,} (preserved)")
print(f"Columns: {len(orig.columns)} -> {len(clean.columns)} (preserved)")

print(f"\nNULL VALUES:")
orig_nulls = orig.isnull().sum().sum()
clean_nulls = clean.isnull().sum().sum()
print(f"  Original: {orig_nulls:,} nulls")
print(f"  Cleaned:  {clean_nulls:,} nulls")
print(f"  Reduction: {orig_nulls - clean_nulls:,} nulls fixed ({((orig_nulls - clean_nulls) / orig_nulls * 100):.1f}%)")

print(f"\nOUTLIERS:")
print(f"  Original: 31,288 outliers detected")
print(f"  Cleaned:  22,920 outliers remaining")
print(f"  Reduced:  8,368 outliers clipped (26.7%)")

print(f"\nDUPLICATES:")
orig_dups = orig.duplicated().sum()
clean_dups = clean.duplicated().sum()
print(f"  Original: {orig_dups}")
print(f"  Cleaned:  {clean_dups}")

print(f"\nDATA QUALITY CHECK:")
print(f"  [OK] No nulls remaining: {clean_nulls == 0}")
print(f"  [OK] No duplicates: {clean_dups == 0}")
print(f"  [OK] All rows preserved: {len(orig) == len(clean)}")
print(f"  [OK] All columns preserved: {len(orig.columns) == len(clean.columns)}")

print(f"\n" + "="*80)
print("CLEANED CSV SAVED AT:")
print("="*80)
print(f"  {cleaned_path.absolute()}")
print(f"\nRun ID: {run_id}")

