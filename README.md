# Agent-Driven Data Preprocessing Pipeline

A multi-agent system for automated data preprocessing using LangGraph orchestration. Each preprocessing step is handled by specialized "Executor Agents" that analyze data quality issues and apply transformations through a restricted tool interface.

## Features

- **Multi-Agent Architecture**: Specialized agents (SchemaFixAgent, CleaningAgent, OutlierAgent) for different preprocessing tasks
- **Restricted Transform DSL**: All data modifications happen through an allowlisted set of operations
- **Smart Imputation**: Automatically determines mean vs median based on data distribution analysis
- **Column Name Standardization**: Automatically fixes column names (spaces, case, special characters)
- **Date Format Detection**: Auto-detects and standardizes date formats
- **Misspelling Detection**: Uses fuzzy matching to detect and correct misspellings in categorical data
- **MongoDB Logging**: All actions, metrics, and artifacts are logged to MongoDB Atlas
- **Guardrails**: Data loss protection, schema validation, and loop detection
- **Versioned Storage**: Dataset versions are saved after each significant action

## Architecture

```
INGEST → SCHEMA_CHECK → SCHEMA_FIX_AGENT (loop) 
  → DQ_CHECK → CLEANING_AGENT (loop) 
  → OUTLIER_AGENT (loop) 
  → POSTCHECK → GUARDRAILS → PUBLISH or STOP
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/Anantaverma20/Agent-Orchestration-Hack.git
cd Agent-Orchestration-Hack/backend
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables:
```bash
cp env.example .env
# Edit .env with your MongoDB URI and OpenAI API key
```

## Usage

### Run on a CSV file:
```bash
python run_on_file_openai.py "path/to/your/file.csv"
```

### Run demo:
```bash
python app/run_demo.py
```

## Transform Operations

The system supports the following allowlisted operations:

- `drop_duplicates`: Remove duplicate rows
- `impute_mean`: Fill nulls with mean (for normal distributions)
- `impute_median`: Fill nulls with median (for skewed distributions)
- `impute_mode`: Fill nulls with mode (for categorical data)
- `cast_type`: Convert column data types
- `trim_strings`: Remove whitespace from strings
- `standardize_dates`: Convert to datetime format
- `standardize_column_names`: Fix column naming issues
- `fix_misspellings`: Correct typos in categorical data
- `clip_iqr`: Clip outliers using IQR method
- `drop_columns`: Remove columns
- `rename_columns`: Rename specific columns

## Metrics Tracked

- **Null Rate**: Overall percentage of null values
- **Duplicate Count**: Number of duplicate rows
- **Outlier Count**: Estimated outliers using IQR method
- **Row Loss Percentage**: Percentage of rows dropped
- **Improvement Score**: Weighted score based on metric improvements

## Guardrails

- **Data Loss Guard**: Stops if >5% of rows are dropped
- **Schema Guard**: Prevents dropping required columns
- **Loop Guard**: Detects when no improvement is made
- **PII Guard**: (Stub for future implementation)

## Project Structure

```
backend/
├── app/
│   ├── agents/          # Executor agents
│   ├── orchestration/   # LangGraph workflow
│   ├── preprocessing/   # DSL and policies
│   ├── storage/         # Local and MongoDB storage
│   ├── tools/           # Restricted tool interface
│   ├── llm/             # LLM client abstraction
│   └── api/             # FastAPI endpoints
├── sample_data/         # Sample CSV files
├── data/                # Processed datasets (gitignored)
└── requirements.txt
```

## Example Output

```
================================================================================
PREPROCESSING RESULTS
================================================================================

Dataset: fifa21 raw data v2.csv
Rows: 18,979 -> 18,979 (preserved)
Columns: 77 -> 77 (preserved)

NULL VALUES:
  Original: 20,561 nulls
  Cleaned:  0 nulls
  Reduction: 20,561 nulls fixed (100.0%)

OUTLIERS:
  Original: 31,288 outliers detected
  Cleaned:  22,920 outliers remaining
  Reduced:  8,368 outliers clipped (26.7%)

DATA QUALITY CHECK:
  [OK] No nulls remaining: True
  [OK] No duplicates: True
  [OK] All rows preserved: True
  [OK] All columns preserved: True
```

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
