# =============================================================================
# CAR PRICE PREDICTION WITH MACHINE LEARNING
# Dataset: CarDekho Used Cars (cardekho.com)
# =============================================================================

import os
import warnings
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor  # type: ignore
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not installed — skipping XGBRegressor.")

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted")

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "car_data.csv")
OUT_DIR   = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(OUT_DIR,   exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# =============================================================================
# 1. LOAD DATA
# =============================================================================
print("=" * 65)
print("  CAR PRICE PREDICTION — OASIS INFOBYTE TASK 3")
print("=" * 65)

df = pd.read_csv(DATA_PATH)
print(f"\n[1] Dataset loaded  ->  {df.shape[0]} rows x {df.shape[1]} columns")
print(df.head())


# =============================================================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================
print("\n[2] EDA")
print("-" * 40)
print(df.info())
print("\nDescriptive Stats:\n", df.describe())
print("\nNull values:\n", df.isnull().sum())
print("\nCategorical value counts:")
# Owner is numeric (0, 1, 3) — value_counts works on all types
for col in ["Fuel_Type", "Selling_type", "Transmission", "Owner"]:
    print(f"\n  {col}:\n{df[col].value_counts()}")

# --- Figure 1: Distribution of Selling Price ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(df["Selling_Price"], bins=30, color="steelblue", edgecolor="white")
axes[0].set_title("Distribution of Selling Price")
axes[0].set_xlabel("Selling Price (Lakhs)")
axes[0].set_ylabel("Frequency")

axes[1].hist(np.log1p(df["Selling_Price"]), bins=30, color="coral", edgecolor="white")
axes[1].set_title("Log-transformed Selling Price")
axes[1].set_xlabel("log(1 + Selling Price)")
axes[1].set_ylabel("Frequency")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "01_selling_price_distribution.png"), dpi=150)
plt.close()

# --- Figure 2: Correlation heatmap (numeric columns only) ---
# Owner is numeric; Year, Selling_Price, Present_Price, Driven_kms are numeric
num_cols = ["Year", "Selling_Price", "Present_Price", "Driven_kms", "Owner"]
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
ax.set_title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "02_correlation_heatmap.png"), dpi=150)
plt.close()

# --- Figure 3: Median Selling Price by categorical columns ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, col in zip(axes, ["Fuel_Type", "Selling_type", "Transmission"]):
    medians = df.groupby(col)["Selling_Price"].median().sort_values(ascending=False)
    medians.plot(kind="bar", ax=ax, color="teal", edgecolor="white")
    ax.set_title(f"Median Price by {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Selling Price (Lakhs)")
    ax.tick_params(axis="x", rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "03_price_by_category.png"), dpi=150)
plt.close()

# --- Figure 4: Scatter plots ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
pairs = [
    ("Present_Price", "Selling_Price"),
    ("Driven_kms",    "Selling_Price"),
    ("Year",          "Selling_Price"),
]
for ax, (x, y) in zip(axes, pairs):
    ax.scatter(df[x], df[y], alpha=0.5, color="purple", edgecolors="none", s=30)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"{x} vs {y}")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "04_scatter_plots.png"), dpi=150)
plt.close()

print("  -> EDA plots saved to outputs/")


# =============================================================================
# 3. FEATURE ENGINEERING & PREPROCESSING
# =============================================================================
print("\n[3] Feature Engineering")
print("-" * 40)

df_model = df.copy()

# Drop Car_Name — high cardinality, not useful as raw text
df_model.drop(columns=["Car_Name"], inplace=True)

# Derive Car_Age from Year (dataset years: 2003–2018, using 2024 as reference)
current_year = 2024
df_model["Car_Age"] = current_year - df_model["Year"]
df_model.drop(columns=["Year"], inplace=True)

# Label-encode the three categorical string columns
# Fuel_Type: CNG/Diesel/Petrol  |  Selling_type: Dealer/Individual  |  Transmission: Automatic/Manual
le = LabelEncoder()
cat_cols = ["Fuel_Type", "Selling_type", "Transmission"]
for col in cat_cols:
    df_model[col] = le.fit_transform(df_model[col])
    print(f"  Encoded '{col}' -> {sorted(df_model[col].unique().tolist())}")

# Owner is already numeric (0, 1, 3) — no encoding needed
print(f"\n  Features after engineering: {df_model.columns.tolist()}")
print(f"  Shape: {df_model.shape}")
print(f"  No missing values: {df_model.isnull().sum().sum() == 0}")


# =============================================================================
# 4. TRAIN / TEST SPLIT
# =============================================================================
X = df_model.drop(columns=["Selling_Price"])
y = df_model["Selling_Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print(f"\n[4] Train/Test split  ->  Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")


# =============================================================================
# 5. MODEL TRAINING & EVALUATION
# =============================================================================
print("\n[5] Model Training & Evaluation")
print("-" * 40)

def evaluate(name, model, X_tr, y_tr, X_te, y_te):
    """Fit model, predict on test set, compute metrics and 5-fold CV R2."""
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)
    mae  = mean_absolute_error(y_te, preds)
    rmse = np.sqrt(mean_squared_error(y_te, preds))
    r2   = r2_score(y_te, preds)
    # n_jobs=1 avoids nested parallelism with tree-based models that have n_jobs=-1
    cv_scores = cross_val_score(model, X_tr, y_tr, cv=5, scoring="r2", n_jobs=1)
    cv = cv_scores.mean()
    print(f"  {name:<30}  MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.4f}  CV-R2={cv:.4f}")
    return {
        "Model": name, "MAE": mae, "RMSE": rmse, "R2": r2, "CV_R2": cv,
        "predictions": preds, "object": model,
    }

models_dict = {
    "Linear Regression":  LinearRegression(),
    "Ridge Regression":   Ridge(alpha=1.0),
    "Lasso Regression":   Lasso(alpha=0.1, max_iter=5000),
    "Random Forest":      RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    "Gradient Boosting":  GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, random_state=42),
}
if XGBOOST_AVAILABLE:
    models_dict["XGBoost"] = XGBRegressor(
        n_estimators=200, learning_rate=0.1, random_state=42, verbosity=0
    )

results = []
for name, model in models_dict.items():
    res = evaluate(name, model, X_train, y_train, X_test, y_test)
    results.append(res)

# Build results DataFrame — exclude non-serialisable keys
results_df = pd.DataFrame([
    {k: v for k, v in r.items() if k not in ("predictions", "object")}
    for r in results
])
results_df.sort_values("R2", ascending=False, inplace=True)
results_df.reset_index(drop=True, inplace=True)   # fix: clean index after sort

best_model_name = results_df.iloc[0]["Model"]
print(f"\n  Best model: {best_model_name}  (R2 = {results_df.iloc[0]['R2']:.4f})")


# =============================================================================
# 6. HYPERPARAMETER TUNING — Random Forest (GridSearchCV)
# =============================================================================
print("\n[6] Hyperparameter Tuning — Random Forest (GridSearchCV)")
print("-" * 40)

param_grid = {
    "n_estimators":      [100, 200, 300],
    "max_depth":         [None, 10, 20],
    "min_samples_split": [2, 5],
}
# n_jobs=1 inside the estimator to avoid nested parallelism with GridSearchCV n_jobs=-1
rf_gs = GridSearchCV(
    RandomForestRegressor(random_state=42, n_jobs=1),
    param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1,   # parallelise over CV folds, not inside estimator
    verbose=0,
)
rf_gs.fit(X_train, y_train)
best_rf      = rf_gs.best_estimator_
preds_tuned  = best_rf.predict(X_test)

mae_t  = mean_absolute_error(y_test, preds_tuned)
rmse_t = np.sqrt(mean_squared_error(y_test, preds_tuned))
r2_t   = r2_score(y_test, preds_tuned)
print(f"  Best params : {rf_gs.best_params_}")
print(f"  Tuned RF    ->  MAE={mae_t:.3f}  RMSE={rmse_t:.3f}  R2={r2_t:.4f}")


# =============================================================================
# 7. FEATURE IMPORTANCE
# =============================================================================
print("\n[7] Feature Importance")
print("-" * 40)

feat_imp = pd.Series(
    best_rf.feature_importances_, index=X.columns
).sort_values(ascending=False)
print(feat_imp.to_string())

fig, ax = plt.subplots(figsize=(9, 5))
feat_imp.plot(kind="bar", ax=ax, color="steelblue", edgecolor="white")
ax.set_title("Feature Importance — Tuned Random Forest")
ax.set_ylabel("Importance Score")
ax.tick_params(axis="x", rotation=30)
# ha='right' aligns rotated labels cleanly
for label in ax.get_xticklabels():
    label.set_ha("right")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "05_feature_importance.png"), dpi=150)
plt.close()


# =============================================================================
# 8. ACTUAL vs PREDICTED + RESIDUAL PLOT
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left: Actual vs Predicted
y_test_vals     = y_test.values          # numpy array for safe .min()/.max()
preds_arr       = preds_tuned            # already numpy array

lo = min(y_test_vals.min(), preds_arr.min()) - 0.5
hi = max(y_test_vals.max(), preds_arr.max()) + 0.5
lims = [lo, hi]

axes[0].scatter(y_test_vals, preds_arr, alpha=0.6, color="darkorange", s=40, edgecolors="none")
axes[0].plot(lims, lims, "k--", lw=1.5, label="Perfect prediction")
axes[0].set_xlim(lims)
axes[0].set_ylim(lims)
axes[0].set_xlabel("Actual Selling Price (Lakhs)")
axes[0].set_ylabel("Predicted Selling Price (Lakhs)")
axes[0].set_title(f"Actual vs Predicted  (R2={r2_t:.4f})")
axes[0].legend()

# Right: Residuals
residuals = y_test_vals - preds_arr
axes[1].scatter(preds_arr, residuals, alpha=0.6, color="seagreen", s=40, edgecolors="none")
axes[1].axhline(0, color="red", linestyle="--", lw=1.5)
axes[1].set_xlabel("Predicted Selling Price (Lakhs)")
axes[1].set_ylabel("Residuals")
axes[1].set_title("Residual Plot")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "06_actual_vs_predicted.png"), dpi=150)
plt.close()


# =============================================================================
# 9. MODEL COMPARISON BAR CHART
# =============================================================================
fig, ax = plt.subplots(figsize=(9, 5))
palette = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]
n = len(results_df)
bars = ax.barh(
    results_df["Model"].tolist(),   # explicit list — avoids index mismatch
    results_df["R2"].tolist(),
    color=palette[:n],
    edgecolor="white",
)
ax.set_xlabel("R2 Score")
ax.set_title("Model Comparison — R2 Score (Test Set)")
ax.set_xlim(0, 1.1)
for bar, val in zip(bars, results_df["R2"].tolist()):
    ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "07_model_comparison.png"), dpi=150)
plt.close()

print("\n  -> All plots saved to outputs/")


# =============================================================================
# 10. SAVE BEST MODEL
# =============================================================================
model_path = os.path.join(MODEL_DIR, "best_random_forest.pkl")
joblib.dump(best_rf, model_path)
print(f"\n[10] Best model saved -> {model_path}")


# =============================================================================
# 11. RESULTS SUMMARY (CSV + TXT)
# =============================================================================
results_df.to_csv(os.path.join(OUT_DIR, "model_results.csv"), index=False)

feature_list = X.columns.tolist()
best_params  = rf_gs.best_params_

summary_lines = [
    "",
    "=" * 62,
    "  CAR PRICE PREDICTION - RESULTS SUMMARY",
    "  AICTE OASIS INFOBYTE SIP - Task 3",
    "=" * 62,
    "",
    f"Dataset       : CarDekho Used Cars (cardekho.com)",
    f"Total Samples : {len(df)}",
    f"Features Used : {feature_list}",
    "",
    "--- Model Performance (Test Set) ---",
    results_df[["Model", "MAE", "RMSE", "R2", "CV_R2"]].to_string(index=False),
    "",
    "--- Best Model (After Tuning) ---",
    f"Model         : Random Forest Regressor",
    f"Best Params   : {best_params}",
    f"MAE           : {mae_t:.4f}  Lakhs",
    f"RMSE          : {rmse_t:.4f}  Lakhs",
    f"R2 Score      : {r2_t:.4f}",
    "",
    "--- Saved Outputs ---",
    "  outputs/01_selling_price_distribution.png",
    "  outputs/02_correlation_heatmap.png",
    "  outputs/03_price_by_category.png",
    "  outputs/04_scatter_plots.png",
    "  outputs/05_feature_importance.png",
    "  outputs/06_actual_vs_predicted.png",
    "  outputs/07_model_comparison.png",
    "  outputs/model_results.csv",
    "  models/best_random_forest.pkl",
    "=" * 62,
    "",
]

summary = "\n".join(summary_lines)
print(summary)

with open(os.path.join(OUT_DIR, "summary.txt"), "w", encoding="utf-8") as f:
    f.write(summary)

print("[Done] Car Price Prediction pipeline complete.")
