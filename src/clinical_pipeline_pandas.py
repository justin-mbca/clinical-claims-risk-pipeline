"""
Production-Ready Clinical Claims Pipeline (Pandas Version)
This version uses Pandas instead of PySpark for environments where Spark setup is problematic.
For production with Spark, use clinical_pipeline.py once Java/PySpark environment is properly configured.
"""

import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import LabelEncoder
import mlflow
import mlflow.xgboost
import logging
import os
from datetime import datetime

# Logging Configuration
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Configuration
class Config:
    DATA_PATH = "data/claims.csv"
    OUTPUT_PATH = "output/processed_claims.parquet"
    MLFLOW_EXPERIMENT = "Healthcare_Claims_Risk_Model"
    LABEL_COL = "risk_label"
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    REQUIRED_COLUMNS = ["patient_id", "claim_id", "icd_code", "cpt_code", "claim_amount", "risk_label"]
    XGBOOST_PARAMS = {
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.1,
        "random_state": 42
    }

def check_data_quality(df, stage="raw"):
    """Perform data quality checks"""
    logger.info(f"Data Quality Check - Stage: {stage}")
    logger.info(f"  Rows: {len(df)}, Columns: {len(df.columns)}")
    
    missing = df.isnull().sum()
    if missing.any():
        logger.warning(f"  Missing values found:")
        for col, count in missing[missing > 0].items():
            logger.warning(f"    {col}: {count} ({count/len(df)*100:.2f}%)")
    
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        logger.warning(f"  Duplicate rows: {duplicates}")
    
    return {
        "stage": stage,
        "rows": len(df),
        "columns": len(df.columns),
        "missing": missing.to_dict(),
        "duplicates": duplicates
    }

def validate_schema(df):
    """Validate required columns exist"""
    missing = set(Config.REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    logger.info("✓ Schema validation passed")

def load_data(path=None):
    """Load claims data with validation"""
    path = path or Config.DATA_PATH
    logger.info(f"Loading data from: {path}")
    
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")
    
    if path.endswith('.csv'):
        df = pd.read_csv(path)
    elif path.endswith('.json'):
        df = pd.read_json(path)
    else:
        raise ValueError(f"Unsupported format: {path}")
    
    logger.info(f"✓ Loaded {len(df)} rows, {len(df.columns)} columns")
    return df

def clean_data(df):
    """Clean and preprocess data"""
    logger.info("Starting data cleaning")
    check_data_quality(df, "before_cleaning")
    
    initial_rows = len(df)
    
    # Fill missing numeric values
    numeric_cols = df.select_dtypes(include=['number']).columns
    for col in numeric_cols:
        if df[col].isnull().any():
            median = df[col].median()
            df[col].fillna(median, inplace=True)
            logger.debug(f"  Filled {col} with median: {median}")
    
    # Fill missing categorical values
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df[col].isnull().any():
            df[col].fillna("Unknown", inplace=True)
    
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    removed = initial_rows - len(df)
    if removed > 0:
        logger.info(f"  Removed {removed} duplicate rows")
    
    # Standardize column names
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    
    check_data_quality(df, "after_cleaning")
    logger.info(f"✓ Data cleaning completed: {len(df)} rows")
    return df

def feature_engineering(df):
    """Generate features for risk prediction"""
    logger.info("Starting feature engineering")
    initial_cols = len(df.columns)
    
    # Encode ICD codes
    if "icd_code" in df.columns:
        le_icd = LabelEncoder()
        df['icd_code_indexed'] = le_icd.fit_transform(df['icd_code'])
        logger.info(f"  Encoded {len(le_icd.classes_)} unique ICD codes")
    
    # Encode CPT codes
    if "cpt_code" in df.columns:
        le_cpt = LabelEncoder()
        df['cpt_code_indexed'] = le_cpt.fit_transform(df['cpt_code'])
        logger.info(f"  Encoded {len(le_cpt.classes_)} unique CPT codes")
    
    # Patient-level aggregations
    if "patient_id" in df.columns and "claim_amount" in df.columns:
        patient_agg = df.groupby("patient_id").agg({
            'claim_id': 'count',
            'claim_amount': ['sum', 'mean', 'max', 'min']
        })
        patient_agg.columns = ['total_claims', 'total_claim_amount', 
                               'avg_claim_amount', 'max_claim_amount', 'min_claim_amount']
        patient_agg.reset_index(inplace=True)
        df = df.merge(patient_agg, on='patient_id', how='left')
        logger.info(f"  Created aggregations for {len(patient_agg)} unique patients")
    
    # Risk features
    if "claim_amount" in df.columns and "avg_claim_amount" in df.columns:
        df['high_cost_claim'] = (df['claim_amount'] > df['avg_claim_amount']).astype(float)
        high_cost = df['high_cost_claim'].sum()
        logger.info(f"  Identified {high_cost} high-cost claims")
    
    if "total_claims" in df.columns:
        df['claim_frequency_risk'] = pd.cut(
            df['total_claims'], 
            bins=[0, 2, 5, 10, float('inf')],
            labels=[0.0, 1.0, 2.0, 3.0]
        ).astype(float)
    
    new_features = len(df.columns) - initial_cols
    logger.info(f"✓ Added {new_features} new features")
    return df

def save_data(df, path=None):
    """Save processed data"""
    path = path or Config.OUTPUT_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    df.to_parquet(path, index=False)
    logger.info(f"✓ Data saved to: {path}")
    return path

def train_model(df, label_col=None):
    """Train XGBoost model with MLflow tracking"""
    label_col = label_col or Config.LABEL_COL
    logger.info(f"Starting model training with label: {label_col}")
    
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found")
    
    X = df.drop(columns=[label_col])
    y = df[label_col]
    X = X.select_dtypes(include=['number'])
    
    logger.info(f"  Training data: {X.shape[0]} samples, {X.shape[1]} features")
    logger.info(f"  Class distribution: {y.value_counts().to_dict()}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=Config.TEST_SIZE, random_state=Config.RANDOM_STATE
    )
    
    mlflow.set_experiment(Config.MLFLOW_EXPERIMENT)
    
    with mlflow.start_run():
        run_id = mlflow.active_run().info.run_id
        logger.info(f"  MLflow run: {run_id}")
        
        model = xgb.XGBClassifier(**Config.XGBOOST_PARAMS)
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Compute metrics
        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        # Log to MLflow
        for k, v in Config.XGBOOST_PARAMS.items():
            mlflow.log_param(k, v)
        mlflow.log_param("num_features", X.shape[1])
        mlflow.log_param("num_samples", X.shape[0])
        
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("roc_auc", roc_auc)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)
        
        mlflow.xgboost.log_model(model, "model")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        mlflow.log_dict(feature_importance.to_dict(), "feature_importance.json")
        
        logger.info("=" * 60)
        logger.info("Model Performance:")
        logger.info(f"  Accuracy:  {accuracy:.4f}")
        logger.info(f"  ROC-AUC:   {roc_auc:.4f}")
        logger.info(f"  Precision: {precision:.4f}")
        logger.info(f"  Recall:    {recall:.4f}")
        logger.info(f"  F1-Score:  {f1:.4f}")
        logger.info("=" * 60)
        logger.info("Top 5 Features:")
        for _, row in feature_importance.head().iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")
        logger.info("=" * 60)
        
        print(f"\n✅ Model trained successfully!")
        print(f"   Accuracy: {accuracy:.4f} | ROC-AUC: {roc_auc:.4f}")
        print(f"   MLflow Run: {run_id}")
    
    return model

def main(data_path=None):
    """Execute end-to-end pipeline"""
    start_time = datetime.now()
    logger.info("=" * 70)
    logger.info("Clinical Claims Pipeline - Production Version")
    logger.info("=" * 70)
    logger.info(f"Started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        df = load_data(data_path)
        validate_schema(df)
        df = clean_data(df)
        df = feature_engineering(df)
        saved_path = save_data(df)
        model = train_model(df)
        
        duration = (datetime.now() - start_time).total_seconds()
        
        logger.info("=" * 70)
        logger.info("✅ Pipeline completed successfully!")
        logger.info(f"   Duration: {duration:.2f} seconds")
        logger.info(f"   Data saved: {saved_path}")
        logger.info("=" * 70)
        
        print("\n" + "=" * 70)
        print("✅ PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 70)
        print(f"Duration: {duration:.2f} seconds")
        print(f"Processed data: {saved_path}")
        print(f"Logs: pipeline.log")
        print(f"MLflow: Run 'mlflow ui' to view experiments")
        print("=" * 70)
        
        return model, saved_path
        
    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}")
        logger.exception("Full traceback:")
        print(f"\n❌ Pipeline failed: {str(e)}")
        raise

if __name__ == "__main__":
    import sys
    data_path = sys.argv[1] if len(sys.argv) > 1 else None
    main(data_path)
