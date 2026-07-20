"""
=============================================================
 House Price Prediction System — Pipeline Runner
=============================================================
 
 Run this script to set up everything in one go:
   $ python run_pipeline.py

 Steps:
   1. Generate dataset (5000 records)
   2. Preprocess data
   3. Train ML models
   4. Launch web app

=============================================================
"""

import os
import sys
import time


def print_banner():
    """Print a nice welcome banner."""
    print()
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 58 + "║")
    print("║   🏠  HOUSE PRICE PREDICTION SYSTEM                     ║")
    print("║   Using Machine Learning                                 ║")
    print("║" + " " * 58 + "║")
    print("║   Locations: Telangana, Andhra Pradesh & Indian Metros   ║")
    print("║   Models: Linear Regression, Decision Tree,              ║")
    print("║           Random Forest, XGBoost                         ║")
    print("║" + " " * 58 + "║")
    print("╚" + "═" * 58 + "╝")
    print()


def run_step(step_num, title, func):
    """Run a pipeline step with nice formatting."""
    print()
    print(f"  ┌─── Step {step_num} ────────────────────────────────────────┐")
    print(f"  │  {title:<50s} │")
    print(f"  └────────────────────────────────────────────────────────┘")
    print()
    
    start = time.time()
    result = func()
    elapsed = time.time() - start
    
    print(f"\n  ⏱️  Step {step_num} completed in {elapsed:.1f} seconds")
    return result


def main():
    print_banner()

    # ── Step 1: Generate Dataset ──
    from generate_dataset import generate_dataset
    run_step(1, "📊 Generating Housing Dataset (5000 records)", generate_dataset)

    # ── Step 2: Preprocess Data ──
    from preprocessing import run_preprocessing
    run_step(2, "🔧 Preprocessing & Feature Engineering", run_preprocessing)

    # ── Step 3: Train Models ──
    from train_models import train_and_evaluate
    run_step(3, "🤖 Training ML Models & Evaluation", train_and_evaluate)

    # ── Step 4: Launch Web App ──
    print()
    print("  ┌────────────────────────────────────────────────────────┐")
    print("  │  Step 4: 🌐 Launching Web Application                 │")
    print("  └────────────────────────────────────────────────────────┘")
    print()
    print("  ✅ All models trained successfully!")
    print("  🌐 Starting Flask web server...")
    print()
    print("  ╔════════════════════════════════════════════════╗")
    print("  ║  Open your browser and go to:                 ║")
    print("  ║  👉  http://127.0.0.1:5000                    ║")
    print("  ║                                               ║")
    print("  ║  1. Register a new account                    ║")
    print("  ║  2. Login with your credentials               ║")
    print("  ║  3. Start predicting house prices! 🎉         ║")
    print("  ║                                               ║")
    print("  ║  Press Ctrl+C to stop the server              ║")
    print("  ╚════════════════════════════════════════════════╝")
    print()

    from app import app, init_db, load_model_artifacts
    from auth import init_db as auth_init
    auth_init()
    load_model_artifacts()
    app.run(debug=False, port=5000)


if __name__ == "__main__":
    main()
