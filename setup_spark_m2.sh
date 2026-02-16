#!/bin/bash
# ============================================
# Setup Spark + Delta Lake + MLflow on Mac M2
# ============================================

echo "Step 1: Install Homebrew (if not already installed)"
if ! command -v brew &> /dev/null
then
    echo "Installing Homebrew..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
else
    echo "Homebrew already installed"
fi

echo "Step 2: Install OpenJDK 11"
echo "Skipping Homebrew OpenJDK install (macOS 13/Xcode 14 compatibility issues)."

echo "Step 3: Install Miniforge (ARM-native Python) if not installed"
if ! command -v conda &> /dev/null
then
    echo "Installing Miniforge..."
    curl -LO https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-arm64.sh
    bash Miniforge3-MacOSX-arm64.sh -b
    export PATH="$HOME/miniforge3/bin:$PATH"
    source ~/.zshrc
else
    echo "Miniforge already installed"
fi

echo "Step 4: Create Python environment for Spark"
conda create -n clinical-pipeline python=3.11 -y
conda activate clinical-pipeline

echo "Step 4b: Install OpenJDK 11 via conda (avoids Homebrew build issues)"
conda install -n clinical-pipeline -y -c conda-forge openjdk=11

# Set environment variables for Java (conda OpenJDK)
export JAVA_HOME="$CONDA_PREFIX"
export PATH="$JAVA_HOME/bin:$PATH"

# Verify Java installation
java -version

echo "Step 5: Install PySpark, Delta Lake, MLflow, and dependencies"
pip install pyspark==3.4.3 delta-spark==2.4.0 mlflow pandas xgboost scikit-learn

echo "Step 6: Verify PySpark"
python -c "from pyspark.sql import SparkSession; spark = SparkSession.builder.master('local[*]').appName('TestSpark').getOrCreate(); print('Spark session created successfully')"

echo "✅ Setup complete! Activate with: conda activate clinical-pipeline"
