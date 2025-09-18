"""
Kaggle Telco Customer Churn - Functional Preprocessing Pipeline
This script provides all preprocessing functionality using functions instead of classes.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import yaml
import joblib
from pathlib import Path


def load_config(config_path="config/config.yaml"):
    """Load configuration from YAML file"""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_data(config):
    """Load the Kaggle Telco dataset"""
    df = pd.read_csv(config["data"]["raw_data_path"])
    print(f"📊 Loaded data with shape {df.shape}")
    print(f"📋 Columns: {list(df.columns)}")
    print("❌ Missing values per column:")
    missing_values = df.isnull().sum()
    for col, missing in missing_values.items():
        if missing > 0:
            print(f"  {col}: {missing}")
    if missing_values.sum() == 0:
        print("  ✅ No missing values found")
    return df


def clean_data(df):
    """Clean Kaggle-specific data issues"""
    print("\n🧼 Cleaning data...")
    df = df.copy()

    # 1. Fix TotalCharges string issue
    print("  🔧 Converting TotalCharges from string to numeric...")
    original_spaces = (df["TotalCharges"] == " ").sum()
    df["TotalCharges"] = df["TotalCharges"].replace(" ", "0")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    print(f"    ✅ Fixed {original_spaces} TotalCharges with spaces")

    # 2. Convert SeniorCitizen to string for consistency
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)

    # 3. Standardize service dependency responses
    service_columns = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"
    ]

    for col in service_columns:
        if col in df.columns:
            before_count = (df[col] == "No internet service").sum()
            df[col] = df[col].replace("No internet service", "No")
            if before_count > 0:
                print(f"    ✅ Standardized {before_count} '{col}' values")

    # 4. Handle MultipleLines
    if "MultipleLines" in df.columns:
        before_count = (df["MultipleLines"] == "No phone service").sum()
        df["MultipleLines"] = df["MultipleLines"].replace("No phone service", "No")
        if before_count > 0:
            print(f"    ✅ Standardized {before_count} 'MultipleLines' values")

    print("  ✅ Data cleaning completed")
    return df


def create_features(df):
    """Create new engineered features"""
    print("\n⚙️ Creating engineered features...")
    df = df.copy()

    # 1. Average monthly charges
    df["AvgMonthlyCharges"] = df["TotalCharges"] / (df["tenure"] + 1)

    # 2. Charge per tenure ratio
    df["ChargePerTenure"] = df["MonthlyCharges"] / (df["tenure"] + 1)

    # 3. Tenure groups
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 100],
        labels=["0-1_year", "1-2_years", "2-4_years", "4+_years"],
        include_lowest=True
    )

    # 4. Monthly charges groups
    df["ChargesGroup"] = pd.cut(
        df["MonthlyCharges"],
        bins=[0, 35, 65, 100, 200],
        labels=["Low", "Medium", "High", "Very_High"],
        include_lowest=True
    )

    # 5. Total services count
    service_cols = [
        "PhoneService", "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
    ]

    df["TotalServices"] = 0
    for col in service_cols:
        if col in df.columns:
            df["TotalServices"] += (df[col] == "Yes").astype(int)

    # 6. Customer value score
    df["CustomerValue"] = df["tenure"] * df["MonthlyCharges"] / 100

    # 7. High risk customer flag
    df["HighRisk"] = (
        (df["Contract"] == "Month-to-month") &
        (df["PaymentMethod"] == "Electronic check") &
        (df["tenure"] < 12)
    ).astype(int)

    # 8. Senior with dependents
    df["SeniorWithDependents"] = (
        (df["SeniorCitizen"] == "1") & 
        (df["Dependents"] == "Yes")
    ).astype(int)

    new_features = [
        "AvgMonthlyCharges", "ChargePerTenure", "TenureGroup", "ChargesGroup",
        "TotalServices", "CustomerValue", "HighRisk", "SeniorWithDependents"
    ]

    print(f"  ✅ Created {len(new_features)} new features:")
    for feature in new_features:
        print(f"    • {feature}")

    return df


def build_preprocessor(df, config):
    """Build sklearn preprocessing pipeline"""
    print("\n🔄 Building preprocessing pipeline...")

    # Get feature lists from config and add engineered features
    categorical_features = config["features"]["categorical_features"] + [
        "TenureGroup", "ChargesGroup"
    ]

    numerical_features = config["features"]["numerical_features"] + [
        "AvgMonthlyCharges", "ChargePerTenure", "TotalServices",
        "CustomerValue", "HighRisk", "SeniorWithDependents"
    ]

    # Keep only features that exist in the dataframe
    categorical_features = [f for f in categorical_features if f in df.columns]
    numerical_features = [f for f in numerical_features if f in df.columns]

    print(f"  📊 Numerical features ({len(numerical_features)}):")
    for feature in numerical_features:
        print(f"    • {feature}")

    print(f"  📊 Categorical features ({len(categorical_features)}):")
    for feature in categorical_features:
        print(f"    • {feature}")

    # Create preprocessing pipelines
    numerical_pipeline = Pipeline([
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore"))
    ])

    # Combine pipelines
    preprocessor = ColumnTransformer([
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ], remainder="drop")

    print("  ✅ Preprocessing pipeline built")
    return preprocessor, categorical_features, numerical_features


def fit_transform(df, config):
    """Complete preprocessing pipeline"""
    print("\n🚀 Starting complete preprocessing pipeline...")

    # Step 1: Clean data
    df_clean = clean_data(df)

    # Step 2: Create features
    df_features = create_features(df_clean)

    # Step 3: Prepare features and target
    target_col = config["features"]["target"]
    drop_cols = config["features"].get("drop_features", ["customerID"])

    # Get feature columns (everything except target and dropped columns)
    feature_cols = [c for c in df_features.columns 
                   if c not in drop_cols + [target_col]]

    X = df_features[feature_cols]
    y = df_features[target_col]

    print(f"\n📊 Dataset summary:")
    print(f"  • Total samples: {len(df_features)}")
    print(f"  • Feature columns: {len(feature_cols)}")
    print(f"  • Target column: {target_col}")
    print(f"  • Dropped columns: {drop_cols}")

    # Step 4: Encode target
    print("\n🎯 Encoding target variable...")
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    target_counts = dict(zip(*np.unique(y_encoded, return_counts=True)))
    target_mapping = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))

    print(f"  Target mapping: {target_mapping}")
    print(f"  Target distribution: {target_counts}")
    churn_rate = target_counts.get(1, 0) / len(y_encoded) * 100
    print(f"  Churn rate: {churn_rate:.1f}%")

    # Step 5: Build and fit preprocessor
    preprocessor, cat_features, num_features = build_preprocessor(df_features, config)

    print("\n🔄 Fitting preprocessor and transforming data...")
    X_transformed = preprocessor.fit_transform(X)

    print(f"\n✅ Preprocessing completed successfully!")
    print(f"  Original shape: {df.shape}")
    print(f"  Final feature matrix shape: {X_transformed.shape}")
    print(f"  Features expanded from {len(X.columns)} to {X_transformed.shape[1]} (due to one-hot encoding)")

    # Return everything needed for training
    return {
        "X_transformed": X_transformed,
        "y_encoded": y_encoded,
        "preprocessor": preprocessor,
        "label_encoder": label_encoder,
        "feature_columns": X.columns.tolist(),
        "categorical_features": cat_features,
        "numerical_features": num_features,
        "target_mapping": target_mapping
    }


def transform_new_data(df, preprocessor, config):
    """Transform new data using fitted preprocessor"""
    print("\n🔄 Transforming new data...")

    # Apply same cleaning and feature engineering
    df_clean = clean_data(df)
    df_features = create_features(df_clean)

    # Prepare features (same logic as training)
    target_col = config["features"]["target"]
    drop_cols = config["features"].get("drop_features", ["customerID"])

    feature_cols = [c for c in df_features.columns 
                   if c not in drop_cols + [target_col]]

    X = df_features[feature_cols]

    # Transform using fitted preprocessor
    X_transformed = preprocessor.transform(X)

    print(f"  ✅ Transformed {len(df)} samples to shape {X_transformed.shape}")
    return X_transformed


def save_preprocessor(preprocessor, label_encoder, filepath="models/preprocessor.joblib"):
    """Save preprocessor and label encoder"""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)

    preprocessing_artifacts = {
        "preprocessor": preprocessor,
        "label_encoder": label_encoder,
        "timestamp": pd.Timestamp.now()
    }

    joblib.dump(preprocessing_artifacts, filepath)
    print(f"\n💾 Saved preprocessing artifacts to {filepath}")


def load_preprocessor(filepath="models/preprocessor.joblib"):
    """Load preprocessor and label encoder"""
    artifacts = joblib.load(filepath)
    print(f"\n📁 Loaded preprocessing artifacts from {filepath}")
    print(f"  Saved at: {artifacts['timestamp']}")
    return artifacts["preprocessor"], artifacts["label_encoder"]


if __name__ == "__main__":
    # Test the functional preprocessing pipeline
    print("🧪 Testing functional preprocessing pipeline...")

    try:
        # Load configuration
        config = load_config()

        # Load data
        df = load_data(config)

        # Run complete preprocessing
        results = fit_transform(df, config)

        # Save preprocessing artifacts
        save_preprocessor(
            results["preprocessor"], 
            results["label_encoder"]
        )

        print("\n🎉 Functional preprocessing pipeline test completed successfully!")
        print(f"\n📈 Summary:")
        print(f"  • Dataset: {df.shape[0]} customers, {df.shape[1]} original columns")
        print(f"  • Processed: {results['X_transformed'].shape[1]} features ready for ML")
        print(f"  • Target: {results['y_encoded'].sum()} churned / {len(results['y_encoded'])} total")
        print(f"  • Artifacts saved to: models/preprocessor.joblib")

    except FileNotFoundError as e:
        print(f"\n❌ File not found: {e}")
        print("\nMake sure you have:")
        print("1. config/config.yaml file")
        print("2. data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv file")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
