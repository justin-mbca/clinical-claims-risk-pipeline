"""
Test script for Clinical Claims Pipeline (without Delta Lake)
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum, avg, max, min, count, when
from pyspark.ml.feature import StringIndexer
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

# Initialize basic Spark session (no Delta)
spark = SparkSession.builder \
    .appName("HealthcarePipeline_Test") \
    .master("local[*]") \
    .getOrCreate()

print("✓ Spark session initialized")

# Load data
df = spark.read.option("header", True).option("inferSchema", True).csv("data/claims.csv")
print(f"✓ Loaded data: {df.count()} rows, {len(df.columns)} columns")
df.show(5)

# Clean data
numeric_cols = [c[0] for c in df.dtypes if c[1] in ("int", "double", "float")]
for col_name in numeric_cols:
    median_value = df.approxQuantile(col_name, [0.5], 0.25)[0]
    df = df.fillna({col_name: median_value})

categorical_cols = [c[0] for c in df.dtypes if c[1] == "string"]
for col_name in categorical_cols:
    df = df.fillna({col_name: "Unknown"})

df = df.dropDuplicates()
df = df.toDF(*[c.lower().replace(" ", "_") for c in df.columns])
print("✓ Data cleaned")

# Feature engineering
if "icd_code" in df.columns:
    indexer_icd = StringIndexer(inputCol="icd_code", outputCol="icd_code_indexed", handleInvalid="keep")
    df = indexer_icd.fit(df).transform(df)

if "cpt_code" in df.columns:
    indexer_cpt = StringIndexer(inputCol="cpt_code", outputCol="cpt_code_indexed", handleInvalid="keep")
    df = indexer_cpt.fit(df).transform(df)

if "patient_id" in df.columns and "claim_amount" in df.columns:
    patient_agg = df.groupBy("patient_id").agg(
        count("claim_id").alias("total_claims"),
        sum("claim_amount").alias("total_claim_amount"),
        avg("claim_amount").alias("avg_claim_amount"),
        max("claim_amount").alias("max_claim_amount"),
        min("claim_amount").alias("min_claim_amount")
    )
    df = df.join(patient_agg, on="patient_id", how="left")

if "claim_amount" in df.columns and "avg_claim_amount" in df.columns:
    df = df.withColumn(
        "high_cost_claim",
        when(col("claim_amount") > col("avg_claim_amount"), 1.0).otherwise(0.0)
    )

if "total_claims" in df.columns:
    df = df.withColumn(
        "claim_frequency_risk",
        when(col("total_claims") > 10, 3.0)
        .when(col("total_claims") > 5, 2.0)
        .when(col("total_claims") > 2, 1.0)
        .otherwise(0.0)
    )

print("✓ Features engineered")
print(f"  Final columns: {df.columns}")

# Train model
pdf = df.toPandas()
label_col = "risk_label"

if label_col not in pdf.columns:
    raise ValueError(f"Label column '{label_col}' not found")

X = pdf.drop(columns=[label_col])
y = pdf[label_col]
X = X.select_dtypes(include=['number'])

print(f"✓ Prepared ML data: {X.shape[0]} samples, {X.shape[1]} features")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_proba)

print(f"✓ Model trained successfully!")
print(f"  - Accuracy: {accuracy:.4f}")
print(f"  - ROC-AUC: {roc_auc:.4f}")

# Feature importance
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n📊 Top 5 Most Important Features:")
print(feature_importance.head().to_string(index=False))

print("\n✅ Pipeline test completed successfully!")

spark.stop()
