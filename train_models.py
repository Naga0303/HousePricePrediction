"""
=============================================================
 House Price Prediction System - Model Training & Evaluation
=============================================================
 This module:
  1. Loads preprocessed data
  2. Trains 4 ML models
  3. Evaluates each model (R², MAE, RMSE)
  4. Saves the best model and all metrics
=============================================================
"""

import pandas as pd
import numpy as np
import os
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

HAS_XGBOOST = False
try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except (ImportError, OSError, Exception):
    print("⚠️  XGBoost not available (missing libomp?). Skipping XGBoost model.")


def load_processed_data():
    """Load the preprocessed features and target."""
    print("\n📂 Loading processed data...")
    X = pd.read_csv("data/X_processed.csv")
    y = pd.read_csv("data/y_processed.csv").squeeze()
    print(f"   Features: {X.shape}, Target: {y.shape}")
    return X, y


def train_and_evaluate():
    """Train all models, evaluate, and save the best one."""
    print("=" * 60)
    print("  🤖 Model Training & Evaluation")
    print("=" * 60)

    X, y = load_processed_data()

    # ── Train-Test Split (80/20) ──
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\n📊 Train set: {X_train.shape[0]} samples")
    print(f"📊 Test set:  {X_test.shape[0]} samples")

    # ── Define Models ──
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42, max_depth=15),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, random_state=42, max_depth=20, n_jobs=-1
        ),
    }

    if HAS_XGBOOST:
        models["XGBoost"] = XGBRegressor(
            n_estimators=200, max_depth=8, learning_rate=0.1,
            random_state=42, verbosity=0
        )

    # ── Train & Evaluate Each Model ──
    results = {}
    best_model_name = None
    best_r2 = -999

    print(f"\n{'─' * 60}")
    print(f"  {'Model':<25s} {'R² Score':>10s} {'MAE (₹)':>15s} {'RMSE (₹)':>15s}")
    print(f"{'─' * 60}")

    for name, model in models.items():
        print(f"\n  🔄 Training {name}...", end=" ", flush=True)

        # Train
        model.fit(X_train, y_train)

        # Predict
        y_pred = model.predict(X_test)

        # Evaluate
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        results[name] = {
            "r2_score": round(r2, 4),
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
        }

        print(f"Done!")
        print(f"  {'→ ' + name:<25s} {r2:>10.4f} {mae:>15,.0f} {rmse:>15,.0f}")

        # Save individual model
        os.makedirs("models", exist_ok=True)
        model_filename = name.lower().replace(" ", "_") + ".pkl"
        joblib.dump(model, f"models/{model_filename}")

        # Track best
        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name

    # ── Save best model reference ──
    best_model = models[best_model_name]
    joblib.dump(best_model, "models/best_model.pkl")

    # ── Save feature importance (for tree-based models) ──
    feature_cols = joblib.load("models/feature_columns.pkl")
    feature_importance = {}

    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        fi_pairs = sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)
        feature_importance = {name: round(float(imp), 4) for name, imp in fi_pairs[:15]}
    else:
        # For Linear Regression, use absolute coefficients
        coeffs = np.abs(best_model.coef_)
        fi_pairs = sorted(zip(feature_cols, coeffs), key=lambda x: x[1], reverse=True)
        feature_importance = {name: round(float(imp), 4) for name, imp in fi_pairs[:15]}

    # ── Save metrics & feature importance ──
    os.makedirs("data", exist_ok=True)

    with open("data/model_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    with open("data/feature_importance.json", "w") as f:
        json.dump(feature_importance, f, indent=2)

    with open("data/best_model_info.json", "w") as f:
        json.dump({
            "name": best_model_name,
            "r2_score": results[best_model_name]["r2_score"],
            "mae": results[best_model_name]["mae"],
            "rmse": results[best_model_name]["rmse"],
        }, f, indent=2)

    # ── Print Summary ──
    print(f"\n{'─' * 60}")
    print(f"\n  🏆 Best Model: {best_model_name}")
    print(f"     R² Score: {best_r2:.4f}")
    print(f"     MAE:  ₹{results[best_model_name]['mae']:,.0f}")
    print(f"     RMSE: ₹{results[best_model_name]['rmse']:,.0f}")
    print(f"\n  📁 All models saved to models/")
    print(f"  📁 Metrics saved to data/model_metrics.json")
    print(f"  📁 Feature importance saved to data/feature_importance.json")
    print("=" * 60)

    return results, best_model_name


if __name__ == "__main__":
    train_and_evaluate()
