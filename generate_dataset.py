"""
=============================================================
 House Price Prediction System - Dataset Generator
=============================================================
 This script generates a realistic synthetic housing dataset
 focused on Telangana and Andhra Pradesh cities in India.
 
 Total Records: 5000
 Locations: 25 (10 Telangana + 10 AP + 5 Other Metros)
=============================================================
"""

import pandas as pd
import numpy as np
import os

# Set random seed for reproducibility
np.random.seed(42)

# ─────────────────────────────────────────────────────────────
# LOCATION CONFIGURATION
# Each location has a price multiplier (per sqft base price)
# and a weight controlling how many samples come from there
# ─────────────────────────────────────────────────────────────

LOCATIONS = {
    # ── TELANGANA (10 cities) ──
    "Hyderabad":      {"base_price": 7500, "weight": 12},
    "Secunderabad":   {"base_price": 6800, "weight": 8},
    "Warangal":       {"base_price": 3800, "weight": 6},
    "Karimnagar":     {"base_price": 3200, "weight": 5},
    "Nizamabad":      {"base_price": 3000, "weight": 4},
    "Khammam":        {"base_price": 2800, "weight": 4},
    "Mahabubnagar":   {"base_price": 2600, "weight": 3},
    "Medak":          {"base_price": 2400, "weight": 3},
    "Nalgonda":       {"base_price": 2500, "weight": 3},
    "Adilabad":       {"base_price": 2300, "weight": 3},

    # ── ANDHRA PRADESH (10 cities) ──
    "Visakhapatnam":  {"base_price": 5500, "weight": 8},
    "Vijayawada":     {"base_price": 5000, "weight": 7},
    "Guntur":         {"base_price": 3500, "weight": 5},
    "Tirupati":       {"base_price": 4200, "weight": 5},
    "Rajahmundry":    {"base_price": 3300, "weight": 4},
    "Kakinada":       {"base_price": 3000, "weight": 4},
    "Nellore":        {"base_price": 2900, "weight": 3},
    "Kurnool":        {"base_price": 2700, "weight": 3},
    "Anantapur":      {"base_price": 2500, "weight": 3},
    "Eluru":          {"base_price": 2600, "weight": 3},

    # ── OTHER INDIAN METROS (5 cities) ──
    "Bangalore":      {"base_price": 8500, "weight": 3},
    "Chennai":        {"base_price": 7000, "weight": 3},
    "Mumbai":         {"base_price": 12000, "weight": 2},
    "Pune":           {"base_price": 7200, "weight": 2},
    "Delhi":          {"base_price": 9000, "weight": 2},
}

NUM_RECORDS = 5000


def generate_dataset():
    """Generate a synthetic housing dataset with realistic Indian prices."""

    print("=" * 60)
    print("  📊 Generating Housing Dataset (5000 records)")
    print("=" * 60)

    # ── Step 1: Determine how many records per location ──
    total_weight = sum(loc["weight"] for loc in LOCATIONS.values())
    location_names = []
    for name, config in LOCATIONS.items():
        count = int(NUM_RECORDS * config["weight"] / total_weight)
        location_names.extend([name] * count)

    # Fill remaining spots randomly (weighted)
    remaining = NUM_RECORDS - len(location_names)
    if remaining > 0:
        weights = [LOCATIONS[name]["weight"] for name in LOCATIONS]
        probs = np.array(weights) / sum(weights)
        extras = np.random.choice(list(LOCATIONS.keys()), size=remaining, p=probs)
        location_names.extend(extras.tolist())

    np.random.shuffle(location_names)

    n = len(location_names)

    # ── Step 2: Generate features ──
    data = {
        "location": location_names,
        "area_sqft": np.random.randint(500, 5000, size=n),
        "bedrooms": np.random.choice([1, 2, 3, 4, 5], size=n, p=[0.1, 0.3, 0.35, 0.2, 0.05]),
        "bathrooms": np.zeros(n, dtype=int),  # will be set based on bedrooms
        "property_age": np.random.randint(0, 50, size=n),
        "distance_to_city_center": np.round(np.random.uniform(0.5, 30, size=n), 1),
        "nearby_schools": np.random.randint(0, 6, size=n),
        "nearby_hospitals": np.random.randint(0, 4, size=n),
        "nearby_transport": np.random.randint(0, 6, size=n),
        "nearby_markets": np.random.randint(0, 5, size=n),
        "has_parking": np.random.choice([0, 1], size=n, p=[0.3, 0.7]),
        "has_lift": np.random.choice([0, 1], size=n, p=[0.5, 0.5]),
        "has_security": np.random.choice([0, 1], size=n, p=[0.4, 0.6]),
        "has_gym": np.random.choice([0, 1], size=n, p=[0.6, 0.4]),
        "has_garden": np.random.choice([0, 1], size=n, p=[0.55, 0.45]),
    }

    # Bathrooms depend on bedrooms (realistic)
    for i in range(n):
        beds = data["bedrooms"][i]
        if beds <= 1:
            data["bathrooms"][i] = 1
        elif beds == 2:
            data["bathrooms"][i] = np.random.choice([1, 2], p=[0.4, 0.6])
        elif beds == 3:
            data["bathrooms"][i] = np.random.choice([2, 3], p=[0.6, 0.4])
        elif beds == 4:
            data["bathrooms"][i] = np.random.choice([2, 3, 4], p=[0.3, 0.5, 0.2])
        else:
            data["bathrooms"][i] = np.random.choice([3, 4, 5], p=[0.4, 0.4, 0.2])

    # ── Step 3: Calculate price using weighted formula ──
    prices = []
    for i in range(n):
        loc = data["location"][i]
        base_price_per_sqft = LOCATIONS[loc]["base_price"]

        # Base price from area
        price = data["area_sqft"][i] * base_price_per_sqft

        # Bedroom bonus
        price += data["bedrooms"][i] * 200000

        # Bathroom bonus
        price += data["bathrooms"][i] * 150000

        # Property age penalty (older = cheaper)
        age_factor = max(0.5, 1 - data["property_age"][i] * 0.008)
        price *= age_factor

        # Distance penalty (farther = cheaper)
        dist_factor = max(0.6, 1 - data["distance_to_city_center"][i] * 0.012)
        price *= dist_factor

        # Facility bonuses
        facility_bonus = (
            data["nearby_schools"][i] * 50000 +
            data["nearby_hospitals"][i] * 80000 +
            data["nearby_transport"][i] * 60000 +
            data["nearby_markets"][i] * 40000
        )
        price += facility_bonus

        # Amenity bonuses
        amenity_bonus = (
            data["has_parking"][i] * 300000 +
            data["has_lift"][i] * 200000 +
            data["has_security"][i] * 250000 +
            data["has_gym"][i] * 150000 +
            data["has_garden"][i] * 100000
        )
        price += amenity_bonus

        # Add random noise (±15%)
        noise = np.random.uniform(0.85, 1.15)
        price *= noise

        # Round to nearest 10000
        price = round(price / 10000) * 10000
        prices.append(max(price, 500000))  # Minimum price ₹5 Lakhs

    data["price"] = prices

    # ── Step 4: Introduce some missing values (realistic) ──
    df = pd.DataFrame(data)

    # Randomly set ~2% of some columns to NaN
    for col in ["property_age", "distance_to_city_center", "nearby_schools",
                "nearby_hospitals", "nearby_markets"]:
        mask = np.random.random(n) < 0.02
        df.loc[mask, col] = np.nan

    # ── Step 5: Save dataset ──
    os.makedirs("data", exist_ok=True)
    filepath = "data/housing_dataset.csv"
    df.to_csv(filepath, index=False)

    print(f"\n  ✅ Dataset generated successfully!")
    print(f"  📁 Saved to: {filepath}")
    print(f"  📊 Total records: {len(df)}")
    print(f"  📍 Locations: {df['location'].nunique()}")
    print(f"\n  Location distribution:")
    print(f"  {'─' * 40}")

    loc_counts = df["location"].value_counts()
    for loc, count in loc_counts.items():
        bar = "█" * int(count / 20)
        print(f"  {loc:20s} {count:4d} {bar}")

    print(f"\n  💰 Price range: ₹{df['price'].min():,.0f} - ₹{df['price'].max():,.0f}")
    print(f"  💰 Mean price:  ₹{df['price'].mean():,.0f}")
    print("=" * 60)

    return df


if __name__ == "__main__":
    generate_dataset()
