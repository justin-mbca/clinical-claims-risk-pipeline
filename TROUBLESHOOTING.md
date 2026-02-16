# Troubleshooting Guide

## Common Issues and Solutions

### 1. MLflow Database Corruption

**Error**: `Can't locate revision identified by 'd3e4f5a6b7c8'`

**Cause**: Corrupted MLflow database from incompatible version or interrupted migration

**Solution**:
```bash
# Delete corrupted database files
rm -f mlflow.db
rm -rf mlruns/

# Re-run pipeline (will create fresh database)
python src/clinical_pipeline_pandas.py
```

### 2. PySpark Java Error

**Error**: `'JavaPackage' object is not callable`

**Cause**: Python 3.14+ has compatibility issues with current PySpark version

**Solutions**:

**Option A**: Use Pandas version (recommended for development)
```bash
python src/clinical_pipeline_pandas.py
```

**Option B**: Use Python 3.10-3.11
```bash
# Create new environment with Python 3.11
python3.11 -m venv .venv311
source .venv311/bin/activate
pip install -r requirements.txt
python src/clinical_pipeline.py
```

**Option C**: Ensure Java 11+ is installed
```bash
# Check Java version
java -version  # Should show 11.x or higher

# On macOS with Homebrew
brew install openjdk@11
```

### 3. Missing Dependencies

**Error**: `ModuleNotFoundError: No module named 'mlflow'`

**Solution**:
```bash
# Install all requirements
pip install -r requirements.txt

# Or install individually
pip install pyspark xgboost scikit-learn pandas mlflow matplotlib
```

### 4. Data File Not Found

**Error**: `FileNotFoundError: Data file not found: data/claims.csv`

**Solution**:
```bash
# Ensure you're in the project root
cd /path/to/clinical-claims-pipeline

# Check if data file exists
ls -la data/claims.csv

# Run with absolute path
python src/clinical_pipeline_pandas.py
```

### 5. Permission Errors

**Error**: `PermissionError: [Errno 13] Permission denied: 'output/processed_claims.parquet'`

**Solution**:
```bash
# Create output directory with proper permissions
mkdir -p output
chmod 755 output

# Or remove locked files
rm -rf output/
```

### 6. MLflow UI Won't Start

**Error**: `Address already in use: 5000`

**Solution**:
```bash
# Use different port
mlflow ui --port 5001

# Or kill existing process
lsof -ti:5000 | xargs kill -9
mlflow ui
```

### 7. Memory Issues with Large Datasets

**Error**: `OutOfMemoryError` or system slowdown

**Solution**:

For Pandas version:
```python
# In clinical_pipeline_pandas.py, process in chunks
df = pd.read_csv('data/claims.csv', chunksize=10000)
```

For PySpark version:
```bash
# Increase Spark memory
export SPARK_DRIVER_MEMORY=4g
export SPARK_EXECUTOR_MEMORY=4g
python src/clinical_pipeline.py
```

### 8. Import Errors in Notebooks

**Error**: `ModuleNotFoundError` when importing project modules

**Solution**:
```python
# Add project root to path in notebook
import sys
sys.path.append('/path/to/clinical-claims-pipeline')

# Or install package in development mode
pip install -e .
```

### 9. Delta Lake Not Available

**Error**: `java.lang.ClassNotFoundException: io.delta.sql.DeltaSparkSessionExtension`

**Solution**:
```bash
# Option A: Install Delta Spark
pip install delta-spark

# Option B: Use Parquet (automatic fallback)
python src/clinical_pipeline.py  # Will use Parquet automatically

# Option C: Spark-submit with Delta JARs
spark-submit --packages io.delta:delta-spark_2.12:3.0.0 src/clinical_pipeline.py
```

### 10. Logging Issues

**Error**: Pipeline runs but no log file created

**Solution**:
```bash
# Check write permissions in current directory
touch pipeline.log
rm pipeline.log

# Or specify log location
export LOG_FILE=/tmp/pipeline.log
python src/clinical_pipeline_pandas.py
```

## Quick Health Check

Run this script to check your environment:

```bash
#!/bin/bash
echo "=== Clinical Claims Pipeline Health Check ==="

echo -n "Python version: "
python --version

echo -n "Java version: "
java -version 2>&1 | head -1

echo -n "Data file exists: "
[ -f data/claims.csv ] && echo "✓" || echo "✗"

echo -n "Can import pandas: "
python -c "import pandas" 2>/dev/null && echo "✓" || echo "✗"

echo -n "Can import xgboost: "
python -c "import xgboost" 2>/dev/null && echo "✓" || echo "✗"

echo -n "Can import mlflow: "
python -c "import mlflow" 2>/dev/null && echo "✓" || echo "✗"

echo -n "Can import pyspark: "
python -c "import pyspark" 2>/dev/null && echo "✓" || echo "✗"

echo "=== End Health Check ==="
```

Save as `health_check.sh`, make executable with `chmod +x health_check.sh`, and run with `./health_check.sh`

## Performance Tips

### Speed Up Development
- Use `clinical_pipeline_pandas.py` for quick iterations
- Comment out MLflow tracking during debugging
- Use smaller sample data for testing

### Optimize Production
- Use PySpark version for large datasets
- Enable Delta Lake for versioning
- Configure Spark memory appropriately
- Use partitioned writes for large outputs

## Getting Help

If issues persist:

1. **Check logs**: `tail -100 pipeline.log`
2. **Verify environment**: Run health check script above
3. **Clean state**: Remove generated files and retry
   ```bash
   rm -rf mlruns/ output/ delta/ mlflow.db pipeline.log
   ```
4. **Update dependencies**: `pip install --upgrade -r requirements.txt`

## Known Limitations

- **PySpark + Python 3.14**: Use Python 3.10-3.11 or Pandas version
- **Delta Lake**: Requires proper Java/Spark configuration
- **Small datasets**: XGBoost may show perfect metrics (overfitting)
- **MLflow migrations**: Occasionally need database recreation

## Success Indicators

A successful run should show:
- ✅ All data loaded
- ✅ Schema validation passed
- ✅ Data quality checks completed
- ✅ Features engineered
- ✅ Model trained (accuracy ~75%, ROC-AUC ~1.0 for test data)
- ✅ Files created:
  - `pipeline.log`
  - `output/processed_claims.parquet`
  - `mlruns/` directory
  - `mlflow.db`

## Contact

For additional support or questions about this portfolio project, please refer to the [README.md](README.md) documentation.
