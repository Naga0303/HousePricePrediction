

from flask import (
    Flask, render_template, request, jsonify,
    session, redirect, url_for, flash
)
import pandas as pd
import numpy as np
import json
import os
import joblib
from auth import init_db, register_user, login_user, login_required

app = Flask(__name__)
app.secret_key = "house-price-prediction-secret-key-2024"

# ── Global state ──
prediction_history = []
model = None
scaler = None
feature_cols = None
numerical_cols = None
location_cols = None
le_condition = None


def load_model_artifacts():
    """Load the trained model and all preprocessor artifacts."""
    global model, scaler, feature_cols, numerical_cols, location_cols, le_condition
    try:
        model = joblib.load("models/best_model.pkl")
        scaler = joblib.load("models/scaler.pkl")
        feature_cols = joblib.load("models/feature_columns.pkl")
        numerical_cols = joblib.load("models/numerical_columns.pkl")
        location_cols = joblib.load("models/location_columns.pkl")
        le_condition = joblib.load("models/label_encoder_condition.pkl")
        print("  ✅ Model and preprocessors loaded successfully!")
    except Exception as e:
        print(f"  ⚠️  Error loading model: {e}")
        print("  💡 Run 'python run_pipeline.py' first to train the model.")


# ─────────────────────────────────────────────────────────────
#  AUTHENTICATION ROUTES
# ─────────────────────────────────────────────────────────────

@app.route("/login", methods=["GET", "POST"])
def login():
    if "user" in session:
        return redirect(url_for("index"))

    if request.method == "POST":
        email = request.form.get("email", "")
        password = request.form.get("password", "")

        success, message, user_data = login_user(email, password)
        if success:
            session["user"] = user_data
            return redirect(url_for("index"))
        else:
            return render_template("login.html", error=message, email=email)

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if "user" in session:
        return redirect(url_for("index"))

    if request.method == "POST":
        name = request.form.get("name", "")
        email = request.form.get("email", "")
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        if password != confirm:
            return render_template("register.html", error="Passwords do not match.",
                                   name=name, email=email)

        success, message = register_user(name, email, password)
        if success:
            return render_template("login.html", success=message)
        else:
            return render_template("register.html", error=message,
                                   name=name, email=email)

    return render_template("register.html")


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))


# ─────────────────────────────────────────────────────────────
#  MAIN PAGE (Protected)
# ─────────────────────────────────────────────────────────────

@app.route("/")
@login_required
def index():
    # Get available locations for dropdown
    try:
        df = pd.read_csv("data/housing_cleaned.csv")
        locations = sorted(df["location"].unique().tolist())
    except:
        locations = []

    return render_template("index.html",
                           user=session.get("user"),
                           locations=locations)


# ─────────────────────────────────────────────────────────────
#  PREDICTION API
# ─────────────────────────────────────────────────────────────

@app.route("/predict", methods=["POST"])
@login_required
def predict():
    """Accept house details and return predicted price."""
    global prediction_history

    if model is None:
        return jsonify({"error": "Model not loaded. Please train the model first."}), 500

    try:
        data = request.get_json()

        # ── Extract input values ──
        area = float(data.get("area_sqft", 1500))
        bedrooms = int(data.get("bedrooms", 3))
        bathrooms = int(data.get("bathrooms", 2))
        property_age = float(data.get("property_age", 10))
        location = data.get("location", "Hyderabad")
        distance = float(data.get("distance_to_city_center", 10))
        nearby_schools = int(data.get("nearby_schools", 2))
        nearby_hospitals = int(data.get("nearby_hospitals", 1))
        nearby_transport = int(data.get("nearby_transport", 3))
        nearby_markets = int(data.get("nearby_markets", 2))
        has_parking = int(data.get("has_parking", 0))
        has_lift = int(data.get("has_lift", 0))
        has_security = int(data.get("has_security", 0))
        has_gym = int(data.get("has_gym", 0))
        has_garden = int(data.get("has_garden", 0))

        # ── Feature engineering ──
        facility_score = (
            nearby_schools * 2 + nearby_hospitals * 3 +
            nearby_transport * 2 + nearby_markets * 1.5
        )
        amenity_score = has_parking + has_lift + has_security + has_gym + has_garden

        # Location rating
        location_ratings = {
            "Hyderabad": 10, "Mumbai": 10, "Delhi": 10, "Bangalore": 10,
            "Chennai": 9, "Pune": 9, "Secunderabad": 8, "Visakhapatnam": 8,
            "Vijayawada": 7, "Tirupati": 7, "Warangal": 6, "Guntur": 6,
            "Karimnagar": 5, "Rajahmundry": 5, "Kakinada": 5, "Nellore": 5,
            "Nizamabad": 4, "Khammam": 4, "Kurnool": 4,
            "Mahabubnagar": 3, "Medak": 3, "Nalgonda": 3,
            "Adilabad": 3, "Anantapur": 3, "Eluru": 3,
        }
        loc_rating = location_ratings.get(location, 5)

        # Property condition
        if property_age <= 5:
            condition = "Excellent"
        elif property_age <= 15:
            condition = "Good"
        elif property_age <= 30:
            condition = "Average"
        else:
            condition = "Old"

        condition_encoded = le_condition.transform([condition])[0]

        # ── Build feature vector ──
        input_dict = {
            "area_sqft": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "property_age": property_age,
            "distance_to_city_center": distance,
            "nearby_schools": nearby_schools,
            "nearby_hospitals": nearby_hospitals,
            "nearby_transport": nearby_transport,
            "nearby_markets": nearby_markets,
            "has_parking": has_parking,
            "has_lift": has_lift,
            "has_security": has_security,
            "has_gym": has_gym,
            "has_garden": has_garden,
            "facility_score": facility_score,
            "amenity_score": amenity_score,
            "location_rating": loc_rating,
            "property_condition_encoded": condition_encoded,
        }

        # Add location one-hot columns
        for col in location_cols:
            loc_name = col.replace("loc_", "")
            input_dict[col] = 1 if loc_name == location else 0

        # Create DataFrame with correct column order
        input_df = pd.DataFrame([input_dict])
        # Ensure all feature columns are present
        for col in feature_cols:
            if col not in input_df.columns:
                input_df[col] = 0
        input_df = input_df[feature_cols]

        # ── Scale numerical features ──
        num_cols_present = [c for c in numerical_cols if c in input_df.columns]
        input_df[num_cols_present] = scaler.transform(input_df[num_cols_present])

        # ── Predict ──
        predicted_price = model.predict(input_df)[0]
        predicted_price = max(predicted_price, 0)
        predicted_price = round(predicted_price / 10000) * 10000

        # ── Price Category ──
        if predicted_price < 3000000:
            category = "Low"
            category_color = "#10b981"
        elif predicted_price < 8000000:
            category = "Medium"
            category_color = "#f59e0b"
        else:
            category = "High"
            category_color = "#ef4444"

        # ── Key factors ──
        key_factors = []
        key_factors.append(f"Area: {area:,.0f} sq.ft")
        key_factors.append(f"Location: {location} (Rating: {loc_rating}/10)")
        key_factors.append(f"Bedrooms: {bedrooms}, Bathrooms: {bathrooms}")
        key_factors.append(f"Property Age: {property_age:.0f} years ({condition})")
        key_factors.append(f"Facility Score: {facility_score:.1f}")
        key_factors.append(f"Amenities: {amenity_score}/5")

        # ── Store in history ──
        history_entry = {
            "location": location,
            "area_sqft": area,
            "bedrooms": bedrooms,
            "price": predicted_price,
            "category": category,
            "user": session.get("user", {}).get("name", "Unknown"),
        }
        prediction_history.append(history_entry)

        return jsonify({
            "predicted_price": predicted_price,
            "formatted_price": f"₹{predicted_price:,.0f}",
            "category": category,
            "category_color": category_color,
            "key_factors": key_factors,
            "location": location,
            "area_sqft": area,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500
# ─────────────────────────────────────────────────────────────
#  DASHBOARD APIS
# ─────────────────────────────────────────────

@app.route("/api/feature-importance")
@login_required
def api_feature_importance():
    """Return feature importance data for chart."""
    try:
        with open("data/feature_importance.json") as f:
            data = json.load(f)
        # Clean up feature names for display
        clean_data = {}
        for key, val in data.items():
            clean_key = key.replace("loc_", "📍 ").replace("_", " ").title()
            clean_data[clean_key] = val
        return jsonify(clean_data)
    except:
        return jsonify({})


@app.route("/api/location-comparison")
@login_required
def api_location_comparison():
    """Return average price by location."""
    try:
        with open("data/location_avg_prices.json") as f:
            data = json.load(f)
        # Sort by price descending
        sorted_data = dict(sorted(data.items(), key=lambda x: x[1], reverse=True))
        return jsonify(sorted_data)
    except:
        return jsonify({})


@app.route("/api/model-metrics")
@login_required
def api_model_metrics():
    """Return model evaluation metrics."""
    try:
        with open("data/model_metrics.json") as f:
            return jsonify(json.load(f))
    except:
        return jsonify({})


@app.route("/api/price-trends")
@login_required
def api_price_trends():
    """Return price trends by area and bedrooms."""
    try:
        df = pd.read_csv("data/housing_cleaned.csv")

        # Price vs Area (binned)
        df["area_bin"] = pd.cut(df["area_sqft"], bins=10).apply(
            lambda x: f"{int(x.left)}-{int(x.right)}"
        )
        area_trend = df.groupby("area_bin")["price"].mean().to_dict()

        # Price vs Bedrooms
        bedroom_trend = df.groupby("bedrooms")["price"].mean().to_dict()
        bedroom_trend = {f"{k} BHK": v for k, v in bedroom_trend.items()}

        return jsonify({
            "area_trend": area_trend,
            "bedroom_trend": bedroom_trend,
        })
    except Exception as e:
        return jsonify({"error": str(e)})


@app.route("/api/best-area")
@login_required
def api_best_area():
    """Suggest best areas based on user budget."""
    try:
        budget = float(request.args.get("budget", 5000000))
        margin = 0.25  # ±25% margin

        df = pd.read_csv("data/housing_cleaned.csv")
        location_stats = df.groupby("location").agg(
            avg_price=("price", "mean"),
            min_price=("price", "min"),
            max_price=("price", "max"),
            avg_area=("area_sqft", "mean"),
            count=("price", "count"),
        ).reset_index()

        # Filter locations within budget ± margin
        lower = budget * (1 - margin)
        upper = budget * (1 + margin)
        matches = location_stats[
            (location_stats["avg_price"] >= lower) &
            (location_stats["avg_price"] <= upper)
        ].sort_values("avg_price")

        results = []
        for _, row in matches.iterrows():
            results.append({
                "location": row["location"],
                "avg_price": round(row["avg_price"]),
                "min_price": round(row["min_price"]),
                "max_price": round(row["max_price"]),
                "avg_area": round(row["avg_area"]),
                "properties": int(row["count"]),
            })

        return jsonify(results)
    except Exception as e:
        return jsonify({"error": str(e)})


@app.route("/api/history")
@login_required
def api_history():
    """Return prediction history."""
    return jsonify(prediction_history[-20:])  # Last 20


# ─────────────────────────────────────────────────────────────
#  START SERVER
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  🏠 House Price Prediction System")
    print("=" * 60)

    # Initialize database
    init_db()

    # Load model
    load_model_artifacts()

    print("\n  🌐 Starting web server...")
    print("  📍 Open: http://127.0.0.1:5000")
    print("=" * 60 + "\n")

    app.run(debug=True, port=5000)
