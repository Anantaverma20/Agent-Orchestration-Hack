"""Check which enhancements were used in the pipeline run."""

import pandas as pd
import sys
from pathlib import Path

if len(sys.argv) < 2:
    print("Usage: python check_enhancements.py <run_id>")
    sys.exit(1)

run_id = sys.argv[1]

# Load original and cleaned
original_path = Path("sample_data/fifa21 raw data v2.csv")
cleaned_path = Path(f"data/{run_id}/current.csv")

orig = pd.read_csv(original_path, encoding='utf-8', low_memory=False)
clean = pd.read_csv(cleaned_path, encoding='utf-8', low_memory=False)

print("="*80)
print("ENHANCEMENT ANALYSIS")
print("="*80)

# Check column name standardization
print("\n1. COLUMN NAME STANDARDIZATION:")
orig_cols = set(orig.columns)
clean_cols = set(clean.columns)
if orig_cols == clean_cols:
    print("  - Column names unchanged (no standardization needed)")
else:
    print("  - Column names were standardized!")
    changed = []
    for orig_col in list(orig_cols)[:10]:
        if orig_col not in clean_cols:
            # Find the new name
            for clean_col in clean_cols:
                if clean_col.lower().replace('_', '') == orig_col.lower().replace(' ', '').replace('-', ''):
                    changed.append((orig_col, clean_col))
                    break
    if changed:
        print("  Examples of changes:")
        for old, new in changed[:5]:
            print(f"    '{old}' -> '{new}'")
    else:
        # Check if there are column name issues
        cols_with_spaces = [c for c in orig.columns if ' ' in str(c)]
        cols_not_lower = [c for c in orig.columns if c != c.lower()]
        print(f"  - Columns with spaces: {len(cols_with_spaces)}")
        print(f"  - Columns not lowercase: {len(cols_not_lower)}")
        if cols_with_spaces:
            print(f"  Examples: {cols_with_spaces[:3]}")

# Check for date standardization
print("\n2. DATE FORMAT STANDARDIZATION:")
date_cols = []
for col in orig.select_dtypes(include=['object']).columns:
    sample = orig[col].dropna().head(5)
    if len(sample) > 0:
        try:
            pd.to_datetime(sample, errors='raise')
            date_cols.append(col)
        except:
            pass

if date_cols:
    print(f"  - Found {len(date_cols)} potential date columns")
    for col in date_cols[:3]:
        orig_type = orig[col].dtype
        clean_type = clean[col].dtype if col in clean.columns else 'N/A'
        print(f"    '{col}': {orig_type} -> {clean_type}")
        if clean_type == 'datetime64[ns]':
            print(f"      ✓ Standardized to datetime!")
else:
    print("  - No date columns detected")

# Check imputation strategy
print("\n3. IMPUTATION STRATEGY:")
orig_nulls = orig.isnull().sum()
clean_nulls = clean.isnull().sum()

null_cols = orig_nulls[orig_nulls > 0].index.tolist()
if null_cols:
    print(f"  - {len(null_cols)} columns had nulls")
    for col in null_cols[:5]:
        orig_null_count = orig_nulls[col]
        clean_null_count = clean_nulls[col] if col in clean_nulls.index else 0
        if clean_null_count == 0:
            # Check if numeric or string
            if orig[col].dtype in ['int64', 'float64']:
                # Check if mean or median was used (can't tell exactly, but check distribution)
                print(f"    '{col}' (numeric): {orig_null_count} nulls -> 0 (imputed)")
            else:
                print(f"    '{col}' (string): {orig_null_count} nulls -> 0 (imputed with mode)")
else:
    print("  - No nulls found in original data")

# Check misspellings (hard to detect automatically, but check for value changes)
print("\n4. MISSPELLING DETECTION:")
# This is harder to detect automatically, but we can check if unique value counts changed
for col in orig.select_dtypes(include=['object']).columns[:5]:
    if col in clean.columns:
        orig_unique = orig[col].nunique()
        clean_unique = clean[col].nunique()
        if clean_unique < orig_unique:
            print(f"  - '{col}': {orig_unique} unique values -> {clean_unique} (possible corrections)")
            break
else:
    print("  - No obvious misspelling corrections detected (or none needed)")

print("\n" + "="*80)
print("SUMMARY")
print("="*80)
print(f"[OK] All nulls fixed: {clean.isnull().sum().sum() == 0}")
print(f"[OK] All rows preserved: {len(orig) == len(clean)}")
print(f"[OK] All columns preserved: {len(orig.columns) == len(clean.columns)}")
print(f"\nCleaned file: {cleaned_path.absolute()}")

