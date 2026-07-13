# =============================================================================
# CAR PRICE PREDICTION — Flask Web Application
# AICTE OASIS INFOBYTE SIP - Task 3
# =============================================================================

import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template

# ── App setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_random_forest.pkl")
DATA_PATH  = os.path.join(BASE_DIR, "data", "car_data.csv")

# ── Load model once at startup ────────────────────────────────────────────────
model = joblib.load(MODEL_PATH)

# ── Load dataset ──────────────────────────────────────────────────────────────
df_raw    = pd.read_csv(DATA_PATH)
car_names = sorted(df_raw["Car_Name"].str.title().unique().tolist())
year_min  = int(df_raw["Year"].min())
year_max  = int(df_raw["Year"].max())

# ── Encoding maps — must match sklearn LabelEncoder alphabetical order ────────
# Verified: LabelEncoder.fit_transform assigns codes by sorted(unique values)
# Fuel_Type:    CNG=0, Diesel=1, Petrol=2
# Selling_type: Dealer=0, Individual=1
# Transmission: Automatic=0, Manual=1
FUEL_MAP         = {"CNG": 0, "Diesel": 1, "Petrol": 2}   # FIX: was Diesel=0 (wrong)
SELLING_MAP      = {"Dealer": 0, "Individual": 1}
TRANSMISSION_MAP = {"Automatic": 0, "Manual": 1}
CURRENT_YEAR     = 2024


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template(
        "index.html",
        car_names=car_names,
        year_min=year_min,
        year_max=year_max,
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)

        # ── Extract inputs
        present_price = float(data["present_price"])
        driven_kms    = float(data["driven_kms"])   # float for safety, model accepts floats
        fuel_type     = str(data["fuel_type"]).strip()
        selling_type  = str(data["selling_type"]).strip()
        transmission  = str(data["transmission"]).strip()
        owner         = int(data["owner"])
        year          = int(data["year"])

        # ── Server-side validation
        errors = []
        if present_price <= 0:
            errors.append("Present price must be greater than 0.")
        if present_price > 200:
            errors.append("Present price seems too high (max 200 Lakhs).")
        if driven_kms < 0:
            errors.append("Driven KMs cannot be negative.")
        if driven_kms > 600000:
            errors.append("Driven KMs value seems too high (max 6,00,000).")
        if fuel_type not in FUEL_MAP:
            errors.append(f"Invalid fuel type: {fuel_type}")
        if selling_type not in SELLING_MAP:
            errors.append(f"Invalid seller type: {selling_type}")
        if transmission not in TRANSMISSION_MAP:
            errors.append(f"Invalid transmission: {transmission}")
        if owner not in [0, 1, 3]:
            errors.append("Owner count must be 0, 1, or 3.")
        if year < year_min or year > year_max:
            errors.append(f"Year must be between {year_min} and {year_max}.")
        if errors:
            return jsonify({"error": " ".join(errors)}), 400

        # ── Feature engineering — identical to training script
        car_age          = CURRENT_YEAR - year
        fuel_enc         = FUEL_MAP[fuel_type]
        selling_enc      = SELLING_MAP[selling_type]
        transmission_enc = TRANSMISSION_MAP[transmission]

        # ── Feature array in exact training column order:
        # Present_Price | Driven_kms | Fuel_Type | Selling_type | Transmission | Owner | Car_Age
        features = np.array([[
            present_price,
            driven_kms,
            fuel_enc,
            selling_enc,
            transmission_enc,
            owner,
            car_age,
        ]])

        prediction = float(model.predict(features)[0])
        prediction = max(0.0, round(prediction, 2))

        # ── Depreciation estimate: how much value lost vs present price
        depreciation_pct = round((1 - prediction / present_price) * 100, 1) if present_price > 0 else 0
        depreciation_pct = max(0, min(depreciation_pct, 99))  # clamp 0–99%

        # ── Category badge
        if prediction < 3:
            confidence_label = "Budget"
            confidence_badge = "budget"
        elif prediction < 8:
            confidence_label = "Mid-Range"
            confidence_badge = "mid"
        else:
            confidence_label = "Premium"
            confidence_badge = "premium"

        return jsonify({
            "predicted_price":    prediction,
            "confidence_label":   confidence_label,
            "confidence_badge":   confidence_badge,
            "car_age":            car_age,
            "depreciation_pct":   depreciation_pct,
            "present_price":      present_price,
        })

    except (KeyError, ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid input: {str(e)}"}), 400
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


@app.route("/analysis-data")
def analysis_data():
    """Return dataset statistics for the Analysis charts page."""
    try:
        df = df_raw.copy()

        # 1. Avg selling price by fuel type
        fuel_price = df.groupby("Fuel_Type")["Selling_Price"].mean().round(2)

        # 2. Avg selling price by transmission
        trans_price = df.groupby("Transmission")["Selling_Price"].mean().round(2)

        # 3. Avg selling price by seller type
        seller_price = df.groupby("Selling_type")["Selling_Price"].mean().round(2)

        # 4. Avg selling price by year
        year_price = df.groupby("Year")["Selling_Price"].mean().round(2).sort_index()

        # 5. Price distribution buckets (0-5, 5-10, 10-15, 15-20, 20+)
        bins   = [0, 3, 6, 10, 15, 20, 200]
        labels = ["0-3L", "3-6L", "6-10L", "10-15L", "15-20L", "20L+"]
        df["price_bucket"] = pd.cut(df["Selling_Price"], bins=bins, labels=labels, right=False)
        price_dist = df["price_bucket"].value_counts().reindex(labels).fillna(0).astype(int)

        # 6. Scatter: present price vs selling price (sample 100 for performance)
        sample = df.sample(min(150, len(df)), random_state=42)
        scatter = {
            "x": sample["Present_Price"].round(2).tolist(),
            "y": sample["Selling_Price"].round(2).tolist(),
        }

        # 7. Owner distribution (count per owner category)
        owner_dist = df["Owner"].value_counts().sort_index()

        # 8. Fuel type count
        fuel_count = df["Fuel_Type"].value_counts()

        return jsonify({
            "fuel_price":    {"labels": fuel_price.index.tolist(),  "values": fuel_price.values.tolist()},
            "trans_price":   {"labels": trans_price.index.tolist(),  "values": trans_price.values.tolist()},
            "seller_price":  {"labels": seller_price.index.tolist(), "values": seller_price.values.tolist()},
            "year_price":    {"labels": year_price.index.tolist(),   "values": year_price.values.tolist()},
            "price_dist":    {"labels": labels,                      "values": price_dist.values.tolist()},
            "scatter":       scatter,
            "owner_dist":    {"labels": [str(x) for x in owner_dist.index.tolist()], "values": owner_dist.values.tolist()},
            "fuel_count":    {"labels": fuel_count.index.tolist(),   "values": fuel_count.values.tolist()},
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/analysis")
def analysis():
    return render_template("analysis.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": "Random Forest Regressor", "records": len(df_raw)})


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Car Price Prediction Web App")
    print("  http://127.0.0.1:5000        — Prediction")
    print("  http://127.0.0.1:5000/analysis — Graphs")
    print("=" * 55)
    app.run(debug=True, port=5000)
