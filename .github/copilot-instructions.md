# Clinical Claims Pipeline - Copilot Instructions

## Project Overview
Healthcare data engineering pipeline combining PySpark ETL with ML-based risk modeling. Processes clinical claims data through Delta Lake for version control, then trains XGBoost models tracked via MLflow.

**Tech Stack**: PySpark, Delta Lake, MLflow, XGBoost/LightGBM

## Architecture

### Data Flow
```
data/claims.csv → PySpark ETL → delta/claims (versioned) → ML Training → MLflow artifacts
```

1. **Load**: Ingest claims data from `data/` directory (CSV/JSON format)
2. **Clean**: Handle missing values, duplicates, type conversions
3. **Feature Engineering**: Encode ICD/CPT codes, aggregate patient-level metrics
4. **Persist**: Save to Delta Lake with versioning at `delta/claims`
5. **ML**: Convert to Pandas, train XGBoost, log to MLflow experiment "Healthcare_Claims_Risk_Model"

### Key Components
- **[src/clinical_pipeline.py](src/clinical_pipeline.py)**: Main orchestration with modular functions
- **data/**: Raw claims input (empty in scaffold, expects CSV with headers)
- **delta/**: Delta Lake storage for versioned datasets
- **notebooks/**: For interactive Jupyter/Databricks exploration

## Development Patterns

### PySpark Conventions
- Use Spark DataFrame API, not RDDs
- Initialize Spark with Delta extensions: `io.delta.sql.DeltaSparkSessionExtension`
- Column operations via `pyspark.sql.functions` (e.g., `col()`, `when()`)
- Always use `.option("header", True)` for CSV reads with inferred schema

### Feature Engineering Specifics
- **ICD/CPT Codes**: Healthcare diagnosis/procedure codes requiring `StringIndexer` or `OneHotEncoder`
- **Patient Aggregations**: Group by patient ID for total claims, average cost, max/min values
- **Risk Scores**: Derive numeric features indicating patient risk level

### MLflow Integration
- Set experiment: `mlflow.set_experiment("Healthcare_Claims_Risk_Model")`
- Track in context: `with mlflow.start_run():`
- Log params, metrics (accuracy, ROC-AUC), and model artifact
- Use `mlflow.xgboost.log_model(model, "model")` for XGBoost artifacts

### Delta Lake Patterns
```python
df.write.format("delta").mode("overwrite").save("delta/claims")
```
- Default mode: "overwrite" for pipeline reruns
- Enables time travel and ACID transactions

## TODO Pattern in Codebase
Functions contain `# TODO: Copilot:` comments marking implementation points. When completing:
1. Implement directly in-place, don't create separate files
2. Use PySpark DataFrame methods (`.fillna()`, `.dropDuplicates()`, `.groupBy()`)
3. For ML sections, include train/test split and metric calculation
4. Always log MLflow parameters and metrics

### Example: Clean Data TODOs
- Fill numeric missing → `.fillna()` with median strategy
- Fill categorical missing → `.fillna("Unknown")` or mode
- Standardize columns → `df.toDF(*[c.lower().replace(" ", "_") for c in df.columns])`

## Running the Pipeline
```bash
spark-submit src/clinical_pipeline.py
```

**Prerequisites**: 
- Spark with Delta Lake JARs installed
- Claims data at `data/claims.csv` with expected schema (patient_id, claim_id, icd_code, cpt_code, claim_amount, risk_label)
- MLflow tracking server (local or remote)

## Critical Context
- **Target Label**: `risk_label` column for binary classification (high/low risk patient)
- **Healthcare Codes**: ICD (diagnosis) and CPT (procedure) are categorical strings requiring encoding before ML
- **Data Volume**: Designed for Spark scale (100K+ records), but converts to Pandas for XGBoost training
- **Experiment Tracking**: All model runs logged to MLflow for reproducibility and comparison

## When Implementing Features
- Maintain modular function structure (don't merge functions)
- Keep comments explaining healthcare domain concepts
- Ensure Spark→Pandas conversion is explicit for ML steps
- Add error handling for missing input files/columns
- Use Delta Lake for all persistent storage (not Parquet/CSV)
