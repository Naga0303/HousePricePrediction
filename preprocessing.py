"""
=============================================================
 House Price Prediction System - Data Preprocessing
=============================================================
 This module handles:
  1. Loading the raw dataset
  2. Handling missing values
  3. Removing outliers (IQR method)
  4. Feature engineering (facility score, location rating, etc.)
  5. Encoding categorical columns
  6. Normalizing numerical features
  7. Saving processed data + preprocessor objects
=============================================================
"""

import pandas as pd
import numpy as np
import os
import json
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder


def load_data(filepath="data/housing_dataset.csv"):
    """Load the raw housing dataset."""
    print("\n📂 Loading dataset...")
    df = pd.read_csv(filepath)
    print(f"   Loaded {len(df)} records with {len(df.columns)} columns")
    return df


def handle_missing_values(df):
    """
    Handle missing values:
    - Numeric columns → fill with median
    - Categorical columns → fill with mode
    """
    print("\n🔧 Handling missing values...")
    missing_before = df.isnull().sum().sum()

    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in ["float64", "int64"]:
                median_val = df[col].median()
                missing_count = df[col].isnull().sum()
                df[col] = df[col].fillna(median_val)
                print(f"   {col}: filled {missing_count} missing → median ({median_val})")
            else:
                mode_val = df[col].mode()[0]
                df[col] = df[col].fillna(mode_val)
                print(f"   {col}: filled missing → mode ({mode_val})")

    missing_after = df.isnull().sum().sum()
    print(f"   ✅ Missing values: {missing_before} → {missing_after}")
    return df


def remove_outliers(df):
    """
    Remove outliers using the IQR (Interquartile Range) method.
    Applied on 'price' and 'area_sqft' columns.
    """
    print("\n🔧 Removing outliers (IQR method)...")
    initial_count = len(df)

    for col in ["price", "area_sqft"]:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df = df[(df[col] >= lower) & (df[col] <= upper)]
        print(f"   {col}: kept values between {lower:,.0f} and {upper:,.0f}")

    removed = initial_count - len(df)
    print(f"   ✅ Removed {removed} outliers ({len(df)} records remaining)")
    return df


def engineer_features(df):
    """
    Create meaningful derived features:
    1. facility_score  — weighted sum of nearby amenities
    2. amenity_score   — count of available amenities
    3. location_rating — numeric score based on city tier
    4. property_condition — category based on age
    """
    print("\n🔧 Engineering features...")

    # 1. Facility Score (weighted)
    df["facility_score"] = (
        df["nearby_schools"] * 2 +
        df["nearby_hospitals"] * 3 +
        df["nearby_transport"] * 2 +
        df["nearby_markets"] * 1.5
    )
    print("   ✅ Created 'facility_score'")

    # 2. Amenity Score (total count)
    amenity_cols = ["has_parking", "has_lift", "has_security", "has_gym", "has_garden"]
    df["amenity_score"] = df[amenity_cols].sum(axis=1)
    print("   ✅ Created 'amenity_score'")

    # 3. Location Rating (tier-based)
    location_ratings = {
        # Tier 1 - Major metros
        "Hyderabad": 10, "Mumbai": 10, "Delhi": 10, "Bangalore": 10,
        "Chennai": 9, "Pune": 9,
        # Tier 2 - Large cities
        "Secunderabad": 8, "Visakhapatnam": 8, "Vijayawada": 7,
        "Tirupati": 7,
        # Tier 3 - Medium cities
        "Warangal": 6, "Guntur": 6, "Karimnagar": 5, "Rajahmundry": 5,
        "Kakinada": 5, "Nellore": 5,
        # Tier 4 - Smaller cities
        "Nizamabad": 4, "Khammam": 4, "Kurnool": 4,
        "Mahabubnagar": 3, "Medak": 3, "Nalgonda": 3,
        "Adilabad": 3, "Anantapur": 3, "Eluru": 3,
    }
    df["location_rating"] = df["location"].map(location_ratings).fillna(5)
    print("   ✅ Created 'location_rating'")

    # 4. Property Condition (based on age)
    conditions = []
    for age in df["property_age"]:
        if age <= 5:
            conditions.append("Excellent")
        elif age <= 15:
            conditions.append("Good")
        elif age <= 30:
            conditions.append("Average")
        else:
            conditions.append("Old")
    df["property_condition"] = conditions
    print("   ✅ Created 'property_condition'")

    # 5. Price per sqft (for analysis, not used as feature)
    df["price_per_sqft"] = (df["price"] / df["area_sqft"]).round(0)

    return df


def encode_and_normalize(df):
    """
    - One-Hot Encode: location
    - Label Encode: property_condition
    - StandardScaler: all numerical features
    
    Returns: processed DataFrame, and saves encoders/scaler
    """
    print("\n🔧 Encoding & normalizing...")

    # Save location averages for API use
    location_avg_prices = df.groupby("location")["price"].mean().to_dict()

    # Label encode property_condition
    le_condition = LabelEncoder()
    df["property_condition_encoded"] = le_condition.fit_transform(df["property_condition"])
    print(f"   ✅ Label encoded 'property_condition': {list(le_condition.classes_)}")

    # One-Hot Encode location
    location_dummies = pd.get_dummies(df["location"], prefix="loc")
    df = pd.concat([df, location_dummies], axis=1)
    print(f"   ✅ One-Hot encoded 'location' → {len(location_dummies.columns)} columns")

    # Identify feature columns (drop non-feature columns)
    drop_cols = ["price", "location", "property_condition", "price_per_sqft"]
    feature_cols = [col for col in df.columns if col not in drop_cols]
    
    # Save feature column names
    X = df[feature_cols].copy()
    y = df["price"].copy()

    # Normalize numerical features
    numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    scaler = StandardScaler()
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
    print(f"   ✅ StandardScaler applied to {len(numerical_cols)} numerical columns")

    # ── Save all preprocessors ──
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(le_condition, "models/label_encoder_condition.pkl")
    joblib.dump(feature_cols, "models/feature_columns.pkl")
    joblib.dump(numerical_cols, "models/numerical_columns.pkl")
    
    # Save location columns for prediction
    location_cols = [col for col in feature_cols if col.startswith("loc_")]
    joblib.dump(location_cols, "models/location_columns.pkl")
    
    # Save location avg prices
    os.makedirs("data", exist_ok=True)
    with open("data/location_avg_prices.json", "w") as f:
        json.dump(location_avg_prices, f, indent=2)
    
    print("   ✅ Saved preprocessors to models/")

    return X, y, feature_cols


def run_preprocessing():
    """Run the complete preprocessing pipeline."""
    print("=" * 60)
    print("  🔄 Data Preprocessing Pipeline")
    print("=" * 60)

    # Step 1: Load
    df = load_data()

    # Step 2: Handle missing values
    df = handle_missing_values(df)

    # Step 3: Remove outliers
    df = remove_outliers(df)

    # Step 4: Feature engineering
    df = engineer_features(df)

    # Save the cleaned (pre-encoding) dataset for visualizations
    df.to_csv("data/housing_cleaned.csv", index=False)
    print("\n📁 Saved cleaned dataset to data/housing_cleaned.csv")

    # Step 5: Encode and normalize
    X, y, feature_cols = encode_and_normalize(df)

    # Save processed data
    X.to_csv("data/X_processed.csv", index=False)
    y.to_csv("data/y_processed.csv", index=False)
    print(f"\n📁 Saved processed features: {X.shape}")

    print("\n" + "=" * 60)
    print("  ✅ Preprocessing Complete!")
    print("=" * 60)

    return X, y


if __name__ == "__main__":
    run_preprocessing()
