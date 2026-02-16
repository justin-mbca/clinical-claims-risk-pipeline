"""
Clinical Claims Data Engineering & Risk Modeling Pipeline
Author: Justin Zhang
Goal: End-to-end healthcare ETL + ML pipeline
Tech Stack: PySpark, Delta Lake, MLflow, XGBoost

Copilot Instructions:
- Generate PySpark code for ETL steps
- Data Cleaning: missing values, duplicates, type conversions
- Feature Engineering: encoding, aggregation, risk scores
- ML Model: XGBoost or LightGBM classifier
- Metrics Calculation: Accuracy, ROC-AUC
- MLflow: log parameters, metrics, model
- Modular functions: load_data, clean_data, feature_engineering, train_model, save_to_delta
- Include clear comments for each step
"""

# ==============================
# Imports
# ==============================
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum, avg, max, min, count, when, isnan, isnull
from pyspark.ml.feature import StringIndexer
import mlflow
import mlflow.xgboost
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
import os
import logging
from datetime import datetime

# ==============================
# Logging Configuration
# ==============================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ==============================
# Configuration
# ==============================
class Config:
    """Pipeline configuration settings"""
    DATA_PATH = "data/claims.csv"
    DELTA_PATH = "delta/claims"
    MLFLOW_EXPERIMENT = "Healthcare_Claims_Risk_Model"
    LABEL_COL = "risk_label"
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    
    # Expected schema columns
    REQUIRED_COLUMNS = ["patient_id", "claim_id", "icd_code", "cpt_code", "claim_amount", "risk_label"]
    
    # XGBoost parameters
    XGBOOST_PARAMS = {
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.1,
        "random_state": 42
    }

# ==============================
# Spark Session Setup
# ==============================
def init_spark(app_name="HealthcarePipeline", use_delta=False):
    """
    Initialize Spark session with optional Delta support
    
    Args:
        app_name: Name of the Spark application
        use_delta: Whether to enable Delta Lake support (requires Delta JARs)
    
    Returns:
        SparkSession object
    """
    logger.info(f"Initializing Spark session: {app_name}")
    
    builder = SparkSession.builder \
        .appName(app_name) \
        .master("local[*]")
    
    if use_delta:
        builder = builder \
            .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
            .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        logger.info("Delta Lake support enabled")
        try:
            from delta import configure_spark_with_delta_pip
            spark = configure_spark_with_delta_pip(builder).getOrCreate()
        except Exception as e:
            logger.error("Delta Lake initialization failed. Ensure delta-spark is installed and compatible.")
            raise
    else:
        spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    logger.info(f"Spark session created successfully - Version: {spark.version}")
    return spark

# ==============================
# Load Data
# ==============================
def load_data(spark, path=None):
    """
    Load claim data (CSV or JSON) into Spark DataFrame with validation
    
    Args:
        spark: SparkSession object
        path: Path to data file (defaults to Config.DATA_PATH)
    
    Returns:
        Spark DataFrame with loaded data
    
    Raises:
        FileNotFoundError: If data file doesn't exist
        ValueError: If file format is unsupported
    """
    path = path or Config.DATA_PATH
    logger.info(f"Loading data from: {path}")
    
    # Check if file exists
    if not os.path.exists(path):
        logger.error(f"Data file not found: {path}")
        raise FileNotFoundError(f"Data file not found: {path}")
    
    try:
        if path.endswith(".csv"):
            df = spark.read.option("header", True).option("inferSchema", True).csv(path)
            logger.info("Loaded CSV file successfully")
        elif path.endswith(".json"):
            df = spark.read.option("multiline", True).option("inferSchema", True).json(path)
            logger.info("Loaded JSON file successfully")
        else:
            raise ValueError(f"Unsupported file format: {path}. Only CSV and JSON are supported.")
        
        logger.info(f"Data loaded: {df.count()} rows, {len(df.columns)} columns")
        logger.info(f"Columns: {df.columns}")
        
        return df
        
    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        raise

# ==============================
# Data Quality Checks
# ==============================
def check_data_quality(df, stage="raw"):
    """
    Perform data quality checks and log statistics
    
    Args:
        df: Spark DataFrame to check
        stage: Pipeline stage name for logging
    
    Returns:
        Dictionary with quality metrics
    """
    logger.info(f"Running data quality checks - Stage: {stage}")
    
    total_rows = df.count()
    total_cols = len(df.columns)
    
    # Check for missing values
    missing_counts = {}
    for col_name in df.columns:
        missing_count = df.filter(col(col_name).isNull() | isnan(col_name)).count()
        if missing_count > 0:
            missing_pct = (missing_count / total_rows) * 100
            missing_counts[col_name] = {"count": missing_count, "percentage": missing_pct}
            logger.warning(f"  {col_name}: {missing_count} missing ({missing_pct:.2f}%)")
    
    # Check for duplicates
    duplicate_count = total_rows - df.dropDuplicates().count()
    if duplicate_count > 0:
        logger.warning(f"  Found {duplicate_count} duplicate rows")
    
    quality_report = {
        "stage": stage,
        "timestamp": datetime.now().isoformat(),
        "total_rows": total_rows,
        "total_columns": total_cols,
        "missing_values": missing_counts,
        "duplicate_rows": duplicate_count
    }
    
    logger.info(f"Quality check complete - Rows: {total_rows}, Columns: {total_cols}")
    return quality_report


def validate_schema(df, required_columns=None):
    """
    Validate that DataFrame has required columns
    
    Args:
        df: Spark DataFrame to validate
        required_columns: List of required column names
    
    Returns:
        Boolean indicating if schema is valid
    
    Raises:
        ValueError: If required columns are missing
    """
    required_columns = required_columns or Config.REQUIRED_COLUMNS
    missing_cols = set(required_columns) - set(df.columns)
    
    if missing_cols:
        logger.error(f"Missing required columns: {missing_cols}")
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    logger.info("Schema validation passed")
    return True


# ==============================
# Data Cleaning
# ==============================
def clean_data(df):
    """
    Clean and preprocess healthcare claim data:
    - Fill missing numeric values (median)
    - Fill missing categorical values ('Unknown')
    - Remove duplicates
    - Standardize column names
    - Convert data types to correct format
    
    Args:
        df: Spark DataFrame to clean
    
    Returns:
        Cleaned Spark DataFrame
    """
    logger.info("Starting data cleaning process")
    
    # Run quality checks before cleaning
    check_data_quality(df, stage="before_cleaning")
    
    initial_count = df.count()
    
    # Step 1: Fill missing numeric columns with median
    numeric_cols = [c[0] for c in df.dtypes if c[1] in ("int", "double", "float")]
    logger.info(f"Filling missing values for {len(numeric_cols)} numeric columns")
    for col_name in numeric_cols:
        median_value = df.approxQuantile(col_name, [0.5], 0.25)[0]
        df = df.fillna({col_name: median_value})
        logger.debug(f"  {col_name}: filled with median = {median_value}")

    # Step 2: Fill missing categorical columns with 'Unknown'
    categorical_cols = [c[0] for c in df.dtypes if c[1] == "string"]
    logger.info(f"Filling missing values for {len(categorical_cols)} categorical columns")
    for col_name in categorical_cols:
        df = df.fillna({col_name: "Unknown"})

    # Step 3: Remove duplicates
    df = df.dropDuplicates()
    duplicate_removed = initial_count - df.count()
    if duplicate_removed > 0:
        logger.info(f"Removed {duplicate_removed} duplicate rows")

    # Step 4: Standardize column names (lowercase, no spaces)
    df = df.toDF(*[c.lower().replace(" ", "_") for c in df.columns])
    logger.info("Standardized column names to lowercase with underscores")
    
    # Run quality checks after cleaning
    check_data_quality(df, stage="after_cleaning")
    
    logger.info(f"Data cleaning completed: {df.count()} rows, {len(df.columns)} columns")
    return df

# ==============================
# Feature Engineering
# ==============================
def feature_engineering(df):
    """
    Generate features for risk prediction:
    - Encode categorical ICD/CPT codes (StringIndexer)
    - Aggregate patient-level features (total claims, average cost, max/min values)
    - Create new numeric risk features
    
    Args:
        df: Cleaned Spark DataFrame
    
    Returns:
        Spark DataFrame with engineered features
    """
    logger.info("Starting feature engineering")
    from pyspark.sql.functions import sum, avg, max, min, count, when
    from pyspark.ml.feature import StringIndexer
    
    initial_cols = len(df.columns)
    
    # Step 1: Encode categorical ICD/CPT codes using StringIndexer
    logger.info("Encoding categorical healthcare codes")
    
    # ICD codes (diagnosis codes) - encode to numeric
    if "icd_code" in df.columns:
        indexer_icd = StringIndexer(inputCol="icd_code", outputCol="icd_code_indexed", handleInvalid="keep")
        df = indexer_icd.fit(df).transform(df)
        unique_icd = df.select("icd_code").distinct().count()
        logger.info(f"  Encoded {unique_icd} unique ICD codes")
    
    # CPT codes (procedure codes) - encode to numeric
    if "cpt_code" in df.columns:
        indexer_cpt = StringIndexer(inputCol="cpt_code", outputCol="cpt_code_indexed", handleInvalid="keep")
        df = indexer_cpt.fit(df).transform(df)
        unique_cpt = df.select("cpt_code").distinct().count()
        logger.info(f"  Encoded {unique_cpt} unique CPT codes")
    
    # Step 2: Aggregate patient-level features (total claims, average cost, max/min values)
    logger.info("Creating patient-level aggregation features")
    if "patient_id" in df.columns and "claim_amount" in df.columns:
        patient_agg = df.groupBy("patient_id").agg(
            count("claim_id").alias("total_claims"),
            sum("claim_amount").alias("total_claim_amount"),
            avg("claim_amount").alias("avg_claim_amount"),
            max("claim_amount").alias("max_claim_amount"),
            min("claim_amount").alias("min_claim_amount")
        )
        
        unique_patients = patient_agg.count()
        logger.info(f"  Created aggregations for {unique_patients} unique patients")
        
        # Join aggregated features back to original dataframe
        df = df.join(patient_agg, on="patient_id", how="left")
    
    # Step 3: Generate risk score features
    logger.info("Generating risk score features")
    
    # Create high-cost claim indicator (claims above average)
    if "claim_amount" in df.columns and "avg_claim_amount" in df.columns:
        df = df.withColumn(
            "high_cost_claim",
            when(col("claim_amount") > col("avg_claim_amount"), 1.0).otherwise(0.0)
        )
        high_cost_count = df.filter(col("high_cost_claim") == 1.0).count()
        logger.info(f"  Identified {high_cost_count} high-cost claims")
    
    # Create claim frequency risk score (patients with many claims are higher risk)
    if "total_claims" in df.columns:
        df = df.withColumn(
            "claim_frequency_risk",
            when(col("total_claims") > 10, 3.0)
            .when(col("total_claims") > 5, 2.0)
            .when(col("total_claims") > 2, 1.0)
            .otherwise(0.0)
        )
        logger.info("  Created claim frequency risk scores")
    
    final_cols = len(df.columns)
    new_features = final_cols - initial_cols
    logger.info(f"Feature engineering completed: added {new_features} new features")
    
    return df

# ==============================
# Save to Delta Lake
# ==============================
def save_to_delta(df, path=None, mode="overwrite", use_delta=False):
    """
    Save Spark DataFrame to Delta Lake or Parquet format with versioning
    
    Args:
        df: Spark DataFrame to save
        path: Output path (defaults to Config.DELTA_PATH)
        mode: Write mode ('overwrite', 'append', etc.)
        use_delta: Whether to use Delta format (requires Delta JARs)
    
    Returns:
        Path where data was saved
    """
    path = path or Config.DELTA_PATH
    logger.info(f"Saving data to: {path}")
    
    try:
        if use_delta:
            df.write.format("delta").mode(mode).save(path)
            logger.info(f"Data saved successfully in Delta Lake format (mode: {mode})")
        else:
            # Fallback to Parquet if Delta is not available
            df.write.format("parquet").mode(mode).save(path)
            logger.info(f"Data saved successfully in Parquet format (mode: {mode})")
        
        logger.info(f"  Rows saved: {df.count()}")
        logger.info(f"  Columns: {len(df.columns)}")
        return path
        
    except Exception as e:
        logger.error(f"Error saving data: {str(e)}")
        raise

# ==============================
# Train ML Model
# ==============================
def train_model(df, label_col=None):
    """
    Train an XGBoost model with comprehensive tracking:
    - Convert Spark DF to Pandas
    - Split into train/test
    - Train model
    - Compute metrics: Accuracy, ROC-AUC, Precision, Recall, F1
    - Track parameters, metrics, model in MLflow
    
    Args:
        df: Spark DataFrame with features and labels
        label_col: Name of label column (defaults to Config.LABEL_COL)
    
    Returns:
        Trained XGBoost model
    """
    label_col = label_col or Config.LABEL_COL
    logger.info(f"Starting model training with label column: {label_col}")
    
    # Convert Spark DF to Pandas
    logger.info("Converting Spark DataFrame to Pandas...")
    pdf = df.toPandas()
    
    # Ensure label column exists
    if label_col not in pdf.columns:
        logger.error(f"Label column '{label_col}' not found in dataframe")
        raise ValueError(f"Label column '{label_col}' not found in dataframe")
    
    X = pdf.drop(columns=[label_col])
    y = pdf[label_col]
    
    # Drop non-numeric columns that can't be used for training
    X = X.select_dtypes(include=['number'])
    feature_names = list(X.columns)
    logger.info(f"Training data prepared: {X.shape[0]} samples, {X.shape[1]} features")
    logger.info(f"Features: {feature_names}")
    
    # Check class distribution
    class_dist = y.value_counts().to_dict()
    logger.info(f"Class distribution: {class_dist}")
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=Config.TEST_SIZE, random_state=Config.RANDOM_STATE
    )
    logger.info(f"Data split: {len(X_train)} training, {len(X_test)} test samples")

    # Initialize MLflow experiment
    mlflow.set_experiment(Config.MLFLOW_EXPERIMENT)
    logger.info(f"MLflow experiment: {Config.MLFLOW_EXPERIMENT}")

    with mlflow.start_run():
        run_id = mlflow.active_run().info.run_id
        logger.info(f"MLflow run started: {run_id}")
        
        # Train XGBoost model
        logger.info("Training XGBoost classifier...")
        model = xgb.XGBClassifier(**Config.XGBOOST_PARAMS)
        model.fit(X_train, y_train)
        logger.info("Model training completed")
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Compute comprehensive metrics
        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        precision = precision_score(y_test, y_pred, average='binary', zero_division=0)
        recall = recall_score(y_test, y_pred, average='binary', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='binary', zero_division=0)
        
        # Log parameters
        for param_name, param_value in Config.XGBOOST_PARAMS.items():
            mlflow.log_param(param_name, param_value)
        mlflow.log_param("test_size", Config.TEST_SIZE)
        mlflow.log_param("num_features", len(feature_names))
        mlflow.log_param("num_samples", len(X))
        
        # Log metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("roc_auc", roc_auc)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)
        
        # Log model
        mlflow.xgboost.log_model(model, "model")
        
        # Log feature importance as artifact
        import matplotlib.pyplot as plt
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        mlflow.log_dict(feature_importance.to_dict(), "feature_importance.json")
        
        # Log model summary
        logger.info("=" * 60)
        logger.info("Model Performance Metrics:")
        logger.info(f"  Accuracy:  {accuracy:.4f}")
        logger.info(f"  ROC-AUC:   {roc_auc:.4f}")
        logger.info(f"  Precision: {precision:.4f}")
        logger.info(f"  Recall:    {recall:.4f}")
        logger.info(f"  F1-Score:  {f1:.4f}")
        logger.info("=" * 60)
        logger.info("Top 5 Most Important Features:")
        for idx, row in feature_importance.head().iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")
        logger.info("=" * 60)
        
        print(f"\n✅ Model trained successfully!")
        print(f"   Accuracy: {accuracy:.4f} | ROC-AUC: {roc_auc:.4f}")
        print(f"   MLflow Run ID: {run_id}")

    return model

# ==============================
# Main Pipeline
# ==============================
def main(use_delta=False, data_path=None):
    """
    Execute the end-to-end healthcare claims pipeline
    
    Args:
        use_delta: Whether to use Delta Lake (requires Delta JARs)
        data_path: Optional path to data file
    
    Returns:
        Trained model and saved data path
    """
    start_time = datetime.now()
    logger.info("=" * 70)
    logger.info("Clinical Claims Data Engineering & Risk Modeling Pipeline")
    logger.info("=" * 70)
    logger.info(f"Pipeline started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # Step 1: Initialize Spark
        spark = init_spark(use_delta=use_delta)
        
        # Step 2: Load data
        df = load_data(spark, path=data_path)
        
        # Step 3: Validate schema
        validate_schema(df)
        
        # Step 4: Clean data
        df = clean_data(df)
        
        # Step 5: Feature engineering
        df = feature_engineering(df)
        
        # Step 6: Save processed data
        saved_path = save_to_delta(df, use_delta=use_delta)
        
        # Step 7: Train ML model
        model = train_model(df)
        
        # Pipeline completion
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        logger.info("=" * 70)
        logger.info("✅ Pipeline completed successfully!")
        logger.info(f"   Duration: {duration:.2f} seconds")
        logger.info(f"   Data saved to: {saved_path}")
        logger.info(f"   MLflow experiment: {Config.MLFLOW_EXPERIMENT}")
        logger.info("=" * 70)
        
        print("\n" + "=" * 70)
        print("✅ PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 70)
        print(f"Duration: {duration:.2f} seconds")
        print(f"Check 'pipeline.log' for detailed logs")
        print(f"Check MLflow UI for experiment tracking")
        print("=" * 70)
        
        spark.stop()
        logger.info("Spark session stopped")
        
        return model, saved_path
        
    except Exception as e:
        logger.error(f"Pipeline failed with error: {str(e)}")
        logger.exception("Full traceback:")
        print(f"\n❌ Pipeline failed: {str(e)}")
        print(f"Check 'pipeline.log' for detailed error information")
        raise

# ==============================
# Run
# ==============================
if __name__ == "__main__":
    import sys
    
    # Parse command line arguments
    use_delta = "--delta" in sys.argv or "-d" in sys.argv
    
    # Check for custom data path
    data_path = None
    for i, arg in enumerate(sys.argv):
        if arg in ["--data", "-f"] and i + 1 < len(sys.argv):
            data_path = sys.argv[i + 1]
    
    # Run pipeline
    main(use_delta=use_delta, data_path=data_path)
