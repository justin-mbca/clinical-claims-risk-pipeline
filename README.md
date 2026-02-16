# Clinical Claims Data Engineering & Risk Modeling Pipeline

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PySpark](https://img.shields.io/badge/PySpark-3.5+-orange.svg)](https://spark.apache.org/downloads.html)
[![MLflow](https://img.shields.io/badge/MLflow-2.0+-green.svg)](https://mlflow.org/)

Production-ready healthcare data engineering pipeline combining ETL processing with machine learning-based risk prediction.

## 🎯 Overview

End-to-end pipeline that:
1. **Ingests** healthcare claims data (CSV/JSON)
2. **Cleans** and validates data quality
3. **Engineers** domain-specific features (ICD/CPT encoding, patient aggregations)
4. **Trains** XGBoost risk prediction model
5. **Tracks** experiments with MLflow
6. **Persists** versioned data (Delta Lake/Parquet)

## 🏗️ Architecture

```
data/claims.csv → ETL Pipeline → Feature Engineering → ML Training → MLflow Tracking
                       ↓                    ↓                ↓
                  Data Quality       Patient-Level      Versioned
                    Checks           Aggregations        Storage
```

### Key Components

- **ETL**: PySpark-based data cleaning and transformation
- **Feature Engineering**: Healthcare-specific encodings and risk scores
- **ML Model**: XGBoost binary classifier for patient risk prediction
- **Storage**: Delta Lake (with Parquet fallback) for versioned data
- **Tracking**: MLflow for experiment management

## 📊 Features

### Data Processing
- ✅ Missing value imputation (median for numeric, "Unknown" for categorical)
- ✅ Duplicate detection and removal
- ✅ Column name standardization
- ✅ Comprehensive data quality checks

### Feature Engineering
- ✅ ICD code encoding (diagnosis codes)
- ✅ CPT code encoding (procedure codes)
- ✅ Patient-level aggregations (total claims, avg/max/min costs)
- ✅ High-cost claim indicators
- ✅ Claim frequency risk scores

### Model Training
- ✅ XGBoost classifier with hyperparameter tuning
- ✅ Train/test split with reproducible random seed
- ✅ Comprehensive metrics: Accuracy, ROC-AUC, Precision, Recall, F1-Score
- ✅ Feature importance analysis

### Production Features
- ✅ Structured logging to file and console
- ✅ Schema validation
- ✅ Error handling and recovery
- ✅ Configuration management
- ✅ MLflow experiment tracking
- ✅ Command-line interface

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Java 11+ (for PySpark)
- pip or conda

### Installation

```bash
# Clone the repository
git clone <your-repo>
cd clinical-claims-pipeline

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install pyspark xgboost scikit-learn pandas mlflow matplotlib

# Optional: For Delta Lake support
pip install delta-spark
```

### Running the Pipeline

#### Option 1: Pandas Version (Recommended for Development)
```bash
python src/clinical_pipeline_pandas.py
```

#### Option 2: PySpark Version (Requires Spark Setup)
```bash
# Without Delta Lake
python src/clinical_pipeline.py

# With Delta Lake
python src/clinical_pipeline.py --delta

# Custom data path
python src/clinical_pipeline.py --data path/to/claims.csv
```

#### Option 3: Spark Submit (Production)
```bash
spark-submit \
  --packages io.delta:delta-spark_2.12:3.0.0 \
  src/clinical_pipeline.py
```

## 📁 Project Structure

```
clinical-claims-pipeline/
├── .github/
│   └── copilot-instructions.md   # AI agent guidance
├── data/
│   └── claims.csv                 # Sample claims data
├── delta/                          # Delta Lake storage (generated)
├── output/                         # Processed data (generated)
├── mlruns/                         # MLflow tracking (generated)
├── notebooks/                      # Jupyter notebooks for exploration
├── src/
│   ├── clinical_pipeline.py       # PySpark version (production)
│   └── clinical_pipeline_pandas.py # Pandas version (development)
├── pipeline.log                    # Execution logs (generated)
└── README.md
```

## 📈 Data Schema

### Input Schema (CSV/JSON)

| Column         | Type    | Description                      |
|----------------|---------|----------------------------------|
| patient_id     | string  | Unique patient identifier        |
| claim_id       | string  | Unique claim identifier          |
| icd_code       | string  | ICD diagnosis code               |
| cpt_code       | string  | CPT procedure code               |
| claim_amount   | float   | Claim cost in dollars            |
| risk_label     | int     | Binary risk label (0=low, 1=high)|

### Generated Features

- `icd_code_indexed`: Numeric encoding of ICD codes
- `cpt_code_indexed`: Numeric encoding of CPT codes
- `total_claims`: Count of claims per patient
- `total_claim_amount`: Sum of claim amounts per patient
- `avg_claim_amount`: Average claim amount per patient
- `max_claim_amount`: Maximum claim amount per patient
- `min_claim_amount`: Minimum claim amount per patient
- `high_cost_claim`: Binary indicator for above-average claims
- `claim_frequency_risk`: Categorical risk score (0-3)

## 🔍 Data Quality Checks

The pipeline performs comprehensive quality checks at multiple stages:

- **Pre-Cleaning**: Identify missing values, duplicates, data types
- **Post-Cleaning**: Verify completeness and consistency
- **Schema Validation**: Ensure required columns exist
- **Class Distribution**: Monitor label balance

All quality metrics are logged to `pipeline.log` and console.

## 📊 MLflow Tracking

View experiment results:

```bash
mlflow ui
```

Navigate to http://localhost:5000 to explore:
- Model parameters and hyperparameters
- Performance metrics (Accuracy, ROC-AUC, Precision, Recall, F1)
- Feature importance rankings
- Model artifacts and versions

## 🛠️ Configuration

Modify settings in `Config` class:

```python
class Config:
    DATA_PATH = "data/claims.csv"
    DELTA_PATH = "delta/claims"
    MLFLOW_EXPERIMENT = "Healthcare_Claims_Risk_Model"
    LABEL_COL = "risk_label"
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    
    XGBOOST_PARAMS = {
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.1,
        "random_state": 42
    }
```

## 📝 Logging

Logs are written to:
- **Console**: INFO level and above
- **File** (`pipeline.log`): All levels including DEBUG

Log format:
```
2026-02-16 10:59:20,302 - INFO - Pipeline started at: 2026-02-16 10:59:20
```

## 🧪 Testing

Run the test version with sample data:

```bash
python test_simple.py
```

Expected output:
```
✅ Pipeline test completed successfully!
   Accuracy: 0.7500 | ROC-AUC: 1.0000
```

## 🔧 Troubleshooting

### PySpark Java Error
**Error**: `'JavaPackage' object is not callable`

**Solution**: Use the Pandas version or ensure Java 11+ is installed:
```bash
java -version  # Should show 11.x or higher
```

### Delta Lake Not Available
**Solution**: Pipeline automatically falls back to Parquet format

### Missing Dependencies
```bash
pip install -r requirements.txt  # If requirements.txt exists
# Or install manually:
pip install pyspark xgboost scikit-learn pandas mlflow matplotlib
```

## 📊 Performance Metrics

Example output from 20-row test dataset:

| Metric     | Value  |
|------------|--------|
| Accuracy   | 0.7500 |
| ROC-AUC    | 1.0000 |
| Precision  | 0.5000 |
| Recall     | 1.0000 |
| F1-Score   | 0.6667 |

Top Features:
1. claim_amount (50.34%)
2. total_claim_amount (41.74%)
3. min_claim_amount (7.91%)

## 🎓 Use Cases

This pipeline demonstrates:
- Healthcare data engineering best practices
- ETL design patterns for clinical data
- Feature engineering for domain-specific problems
- Production ML pipeline with experiment tracking
- Data quality and validation frameworks

Suitable for:
- Clinical Healthcare Data Engineer portfolios
- ML Engineer showcase projects
- ETL pipeline demonstrations
- Healthcare analytics prototypes

## 📚 Technologies Used

- **PySpark**: Distributed data processing
- **Delta Lake**: Versioned data lakehouse
- **XGBoost**: Gradient boosting classifier
- **MLflow**: Experiment tracking and model registry
- **Pandas**: Data manipulation (dev version)
- **scikit-learn**: ML utilities and metrics

## 🤝 Contributing

This is a portfolio/demonstration project. For improvements:

1. Fork the repository
2. Create a feature branch
3. Make changes with tests
4. Submit a pull request

## 📄 License

MIT License - See LICENSE file for details

## 👤 Author

**Justin Zhang**  
Clinical Healthcare Data Engineer

---

**Note**: This project uses synthetic data for demonstration. For production use with real PHI/PII data, ensure HIPAA compliance and proper data governance.
