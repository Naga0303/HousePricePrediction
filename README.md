# 🏠 House Price Prediction System

> A Machine Learning-based system that predicts house prices across using advanced regression algorithms.

---

## 📸 Features

- **🔮 Price Prediction** — Enter house details and get instant ML-powered predictions
- **📊 Analytics Dashboard** — Feature importance, location comparison, model performance, and price trends
- **💡 Budget Suggestions** — Find the best area based on your budget
- **🔒 Authentication** — Secure login/registration system
- **📝 History** — Track all your predictions

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    USER (Web Browser)                     │
│         Login/Register → Prediction Form → Dashboard     │
└──────────────────────┬───────────────────────────────────┘
                       │ HTTP
┌──────────────────────▼───────────────────────────────────┐
│                   Flask Web Server (app.py)               │
│  /login  /register  /predict  /api/*                     │
└──────────────────────┬───────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────┐
│               ML Pipeline                                │
│  generate_dataset.py → preprocessing.py → train_models.py│
│                                                          │
│  Models: Linear Regression, Decision Tree,               │
│          Random Forest, XGBoost                          │
└──────────────────────┬───────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────┐
│  Data Storage                                            │
│  SQLite (users.db) │ CSV (dataset) │ PKL (models)       │
└──────────────────────────────────────────────────────────┘
```

---

## 📍 Locations Covered

| State | Cities |
|-------|--------|
| **Telangana** | Hyderabad, Secunderabad, Warangal, Karimnagar, Nizamabad, Khammam, Mahabubnagar, Medak, Nalgonda, Adilabad |
| **Andhra Pradesh** | Visakhapatnam, Vijayawada, Guntur, Tirupati, Rajahmundry, Kakinada, Nellore, Kurnool, Anantapur, Eluru |
| **Other Metros** | Bangalore, Chennai, Mumbai, Pune, Delhi |

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Everything (One Command!)

```bash
python run_pipeline.py
```

This will:
1. Generate 5000 housing records
2. Preprocess and engineer features
3. Train 4 ML models and evaluate them
4. Start the web server at **http://127.0.0.1:5000**

### 3. Use the App

1. **Register** a new account
2. **Login** with your credentials
3. **Enter house details** and click "Predict Price"
4. **Explore** the analytics dashboard

---

## 🧠 Algorithms Explained (Simple Language)

### Linear Regression
> Draws the best straight line through data points. Like finding the trend — if more area generally means more price, it learns that relationship.

### Decision Tree
> Like a game of 20 questions. "Is the area > 2000 sqft? Is it in Hyderabad? Is it new?" Each answer leads to a more accurate price prediction.

### Random Forest
> Imagine 100 Decision Trees, each looking at different parts of the data. They all vote on the final price — like asking 100 experts and taking the average opinion.

### XGBoost
> The smartest algorithm here. It trains many small models, each one learning from the mistakes of the previous one. Like a student who reviews wrong answers to improve.

---

## 📊 Model Evaluation Metrics

| Metric | What It Means | Good Value |
|--------|--------------|------------|
| **R² Score** | How well the model explains price variation (0 to 1) | > 0.85 |
| **MAE** | Average error in rupees | Lower is better |
| **RMSE** | Like MAE but penalizes big errors more | Lower is better |

---

## 📁 Project Structure

```
naga/
├── run_pipeline.py        # 🚀 Run everything (start here!)
├── generate_dataset.py    # 📊 Creates 5000 housing records
├── preprocessing.py       # 🔧 Cleans data & engineers features
├── train_models.py        # 🤖 Trains & evaluates 4 ML models
├── app.py                 # 🌐 Flask web server
├── auth.py                # 🔒 Login/registration system
├── requirements.txt       # 📦 Python dependencies
├── templates/
│   ├── login.html         # 🔐 Login page
│   ├── register.html      # 📝 Registration page
│   └── index.html         # 🏠 Main dashboard
├── static/
│   ├── style.css          # 🎨 Dark theme styles
│   └── app.js             # ⚡ Frontend JavaScript
├── data/                  # 📁 Generated datasets & metrics
└── models/                # 📁 Saved ML models
```

---

## 🗄️ Database Schema

### Users Table (`users.db`)

| Column | Type | Description |
|--------|------|-------------|
| id | INTEGER (PK) | Auto-incrementing user ID |
| name | TEXT | User's full name |
| email | TEXT (UNIQUE) | Email address |
| password_hash | TEXT | Bcrypt hashed password |
| created_at | TIMESTAMP | Registration timestamp |

### Dataset Columns (`housing_dataset.csv`)

| Column | Type | Description |
|--------|------|-------------|
| area_sqft | int | House area in square feet |
| bedrooms | int | Number of bedrooms (1-5) |
| bathrooms | int | Number of bathrooms (1-5) |
| property_age | int | Age of property in years |
| location | str | City name |
| distance_to_city_center | float | Distance in km |
| nearby_schools | int | Count of nearby schools |
| nearby_hospitals | int | Count of nearby hospitals |
| nearby_transport | int | Count of transport options |
| nearby_markets | int | Count of nearby markets |
| has_parking | int | 0 or 1 |
| has_lift | int | 0 or 1 |
| has_security | int | 0 or 1 |
| has_gym | int | 0 or 1 |
| has_garden | int | 0 or 1 |
| price | int | House price in ₹ (target) |

---

## 🎓 Built For

This is an academic mini-project demonstrating:
- Data preprocessing and feature engineering
- Multiple ML regression algorithms
- Model evaluation and comparison
- Full-stack web development
- User authentication
- Data visualization

**Made with ❤️ using Python, Flask, scikit-learn, XGBoost & Chart.js**
