"""
Simple test for Clinical Claims Pipeline logic (without Spark)
Tests the core logic using Pandas instead of PySpark
"""

import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder

print("=" * 60)
print("Clinical Claims Pipeline - Simple Test")
print("=" * 60)

# Load data
df = pd.read_csv("data/claims.csv")
print(f"\n✓ Loaded data: {len(df)} rows, {len(df.columns)} columns")
print(f"  Columns: {list(df.columns)}")
print(f"\nFirst 5 rows:")
print(df.head())

# Clean data
print("\n" + "=" * 60)
print("Data Cleaning")
print("=" * 60)

# Fill missing numeric values
numeric_cols = df.select_dtypes(include=['number']).columns
for col_name in numeric_cols:
    df[col_name].fillna(df[col_name].median(), inplace=True)

# Fill missing categorical values
categorical_cols = df.select_dtypes(include=['object']).columns
for col_name in categorical_cols:
    df[col_name].fillna("Unknown", inplace=True)

# Remove duplicates
df.drop_duplicates(inplace=True)

# Standardize column names
df.columns = [c.lower().replace(" ", "_") for c in df.columns]

print(f"✓ Data cleaned: {len(df)} rows after deduplication")

# Feature engineering
print("\n" + "=" * 60)
print("Feature Engineering")
print("=" * 60)

# Encode ICD codes
if "icd_code" in df.columns:
    le_icd = LabelEncoder()
    df['icd_code_indexed'] = le_icd.fit_transform(df['icd_code'])
    print(f"✓ Encoded ICD codes: {len(le_icd.classes_)} unique codes")

# Encode CPT codes  
if "cpt_code" in df.columns:
    le_cpt = LabelEncoder()
    df['cpt_code_indexed'] = le_cpt.fit_transform(df['cpt_code'])
    print(f"✓ Encoded CPT codes: {len(le_cpt.classes_)} unique codes")

# Aggregate patient-level features
if "patient_id" in df.columns and "claim_amount" in df.columns:
    patient_agg = df.groupby("patient_id").agg({
        'claim_id': 'count',
        'claim_amount': ['sum', 'mean', 'max', 'min']
    })
    patient_agg.columns = ['total_claims', 'total_claim_amount', 
                           'avg_claim_amount', 'max_claim_amount', 'min_claim_amount']
    patient_agg.reset_index(inplace=True)
    
    df = df.merge(patient_agg, on='patient_id', how='left')
    print(f"✓ Added patient aggregations: {len(patient_agg.columns)-1} new features")

# Create high-cost claim indicator
if "claim_amount" in df.columns and "avg_claim_amount" in df.columns:
    df['high_cost_claim'] = (df['claim_amount'] > df['avg_claim_amount']).astype(float)
    print(f"✓ Created high-cost claim indicator")

# Create claim frequency risk score
if "total_claims" in df.columns:
    df['claim_frequency_risk'] = pd.cut(
        df['total_claims'], 
        bins=[0, 2, 5, 10, float('inf')],
        labels=[0.0, 1.0, 2.0, 3.0]
    ).astype(float)
    print(f"✓ Created claim frequency risk score")

print(f"\nFinal feature count: {len(df.columns)} columns")

# Train model
print("\n" + "=" * 60)
print("Model Training")
print("=" * 60)

label_col = "risk_label"
if label_col not in df.columns:
    raise ValueError(f"Label column '{label_col}' not found")

# Prepare features and labels
X = df.drop(columns=[label_col])
y = df[label_col]

# Keep only numeric columns
X = X.select_dtypes(include=['number'])
print(f"✓ Prepared ML data: {X.shape[0]} samples, {X.shape[1]} features")
print(f"  Feature names: {list(X.columns)}")

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"✓ Split data: {len(X_train)} training, {len(X_test)} test samples")

# Train XGBoost
model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    random_state=42
)
model.fit(X_train, y_train)
print(f"✓ Model trained: XGBoost classifier")

# Predictions and metrics
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_proba)

print(f"\n" + "=" * 60)
print("Model Performance")
print("=" * 60)
print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"ROC-AUC:   {roc_auc:.4f}")

# Feature importance
print(f"\n" + "=" * 60)
print("Top 10 Most Important Features")
print("=" * 60)
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

for idx, row in feature_importance.head(10).iterrows():
    print(f"  {row['feature']:30s}: {row['importance']:.4f}")

print(f"\n" + "=" * 60)
print("✅ Pipeline test completed successfully!")
print("=" * 60)
