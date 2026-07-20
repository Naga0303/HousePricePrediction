"""
=============================================================
 House Price Prediction System - Authentication Module
=============================================================
 Handles user registration, login, logout using SQLite.
 Passwords are hashed using werkzeug security utilities.
=============================================================
"""
import sqlite3
import os
from functools import wraps
from flask import session, redirect, url_for, flash
from werkzeug.security import generate_password_hash, check_password_hash
DATABASE = "data/users.db"
def get_db():
    """Get a database connection."""
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create the users table if it doesn't exist."""
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()
    print("  ✅ Database initialized (data/users.db)")


def register_user(name, email, password):
    """
    Register a new user.
    Returns: (success: bool, message: str)
    """
    if not name or not email or not password:
        return False, "All fields are required."

    if len(password) < 6:
        return False, "Password must be at least 6 characters."

    if "@" not in email or "." not in email:
        return False, "Please enter a valid email address."

    conn = get_db()
    try:
        conn.execute(
            "INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
            (name.strip(), email.strip().lower(),
             generate_password_hash(password, method="pbkdf2:sha256"))
        )
        conn.commit()
        return True, "Registration successful! Please login."
    except sqlite3.IntegrityError:
        return False, "An account with this email already exists."
    finally:
        conn.close()


def login_user(email, password):
    """
    Verify login credentials.
    Returns: (success: bool, message: str, user_dict or None)
    """
    if not email or not password:
        return False, "Please enter both email and password.", None

    conn = get_db()
    user = conn.execute(
        "SELECT * FROM users WHERE email = ?",
        (email.strip().lower(),)
    ).fetchone()
    conn.close()

    if user is None:
        return False, "No account found with this email.", None

    if not check_password_hash(user["password_hash"], password):
        return False, "Incorrect password.", None

    user_dict = {
        "id": user["id"],
        "name": user["name"],
        "email": user["email"],
    }
    return True, "Login successful!", user_dict


def login_required(f):
    """Decorator to protect routes that require login."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated_function