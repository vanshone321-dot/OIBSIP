"""
Iris Flower Classification - Model Training Script
====================================================
Trains and evaluates multiple ML classifiers on the Iris dataset.
Saves the best model to models/iris_model.pkl for use in the app.
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)

# Classifiers
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

warnings.filterwarnings("ignore")

# ─── Configuration ───────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
RANDOM_STATE = 42
TEST_SIZE     = 0.2
MODEL_DIR     = os.path.join(BASE_DIR, "models")
PLOT_DIR      = os.path.join(BASE_DIR, "plots")
DATA_PATH     = os.path.join(BASE_DIR, "data", "iris.csv")

SPECIES_MAP   = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
FEATURE_NAMES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

# ─── Helpers ─────────────────────────────────────────────────────────────────

def load_data():
    """Load iris data from CSV (or sklearn fallback)."""
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        X = df[FEATURE_NAMES].values
        y = df["species"].map({"setosa": 0, "versicolor": 1, "virginica": 2}).values
        print(f"Loaded dataset from {DATA_PATH}  →  {X.shape[0]} samples")
    else:
        print("CSV not found, loading from sklearn built-in dataset …")
        iris = load_iris()
        X, y = iris.data, iris.target

    return X, y


def build_classifiers():
    """Return a dict of classifier pipelines to compare."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=200, random_state=RANDOM_STATE)),
        ]),
        "K-Nearest Neighbors": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "Support Vector Machine": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=1.0, gamma="scale",
                        probability=True, random_state=RANDOM_STATE)),
        ]),
        "Decision Tree": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)),
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE)),
        ]),
    }


def evaluate_classifiers(classifiers, X_train, X_test, y_train, y_test):
    """Train every classifier, print metrics, return results dict."""
    results = {}

    print("\n" + "=" * 65)
    print(f"{'Model':<28} {'CV Accuracy':>12} {'Test Accuracy':>14}")
    print("=" * 65)

    for name, pipeline in classifiers.items():
        # 5-fold cross-validation on training set
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="accuracy")

        # Fit & test
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)

        results[name] = {
            "pipeline":   pipeline,
            "cv_mean":    cv_scores.mean(),
            "cv_std":     cv_scores.std(),
            "test_acc":   test_acc,
            "y_pred":     y_pred,
        }

        print(
            f"{name:<28} {cv_scores.mean():.4f} ± {cv_scores.std():.4f}"
            f"   {test_acc:.4f}"
        )

    print("=" * 65)
    return results


def plot_confusion_matrix(y_test, y_pred, model_name):
    """Save a confusion matrix heatmap."""
    os.makedirs(PLOT_DIR, exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    labels = list(SPECIES_MAP.values())

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels, ax=ax
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold")
    ax.set_ylabel("Actual", fontsize=11)
    ax.set_xlabel("Predicted", fontsize=11)
    plt.tight_layout()

    fname = model_name.lower().replace(" ", "_")
    path = os.path.join(PLOT_DIR, f"confusion_{fname}.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_accuracy_comparison(results):
    """Bar chart comparing all models."""
    os.makedirs(PLOT_DIR, exist_ok=True)
    names  = list(results.keys())
    cv_acc = [results[n]["cv_mean"]  for n in names]
    t_acc  = [results[n]["test_acc"] for n in names]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width/2, cv_acc, width, label="CV Accuracy",   color="#4C72B0")
    bars2 = ax.bar(x + width/2, t_acc,  width, label="Test Accuracy",  color="#DD8452")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0.85, 1.02)
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Comparison — Iris Classification", fontsize=13, fontweight="bold")
    ax.legend()
    ax.bar_label(bars1, fmt="%.3f", padding=2, fontsize=8)
    ax.bar_label(bars2, fmt="%.3f", padding=2, fontsize=8)
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, "model_comparison.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_feature_importance(best_pipeline):
    """Feature importance from Random Forest (if available)."""
    clf = best_pipeline.named_steps["clf"]
    if not hasattr(clf, "feature_importances_"):
        return

    os.makedirs(PLOT_DIR, exist_ok=True)
    importances = clf.feature_importances_
    indices = np.argsort(importances)[::-1]
    sorted_features = [FEATURE_NAMES[i] for i in indices]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(sorted_features[::-1], importances[indices[::-1]], color="#55A868")
    ax.set_xlabel("Importance Score")
    ax.set_title("Feature Importances", fontsize=13, fontweight="bold")
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, "feature_importance.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_pairplot(X, y):
    """Pairplot of all four features coloured by species."""
    os.makedirs(PLOT_DIR, exist_ok=True)
    df = pd.DataFrame(X, columns=FEATURE_NAMES)
    df["species"] = [SPECIES_MAP[yi] for yi in y]

    palette = {"Setosa": "#4C72B0", "Versicolor": "#DD8452", "Virginica": "#55A868"}
    g = sns.pairplot(df, hue="species", palette=palette, diag_kind="kde", height=2.2)
    g.figure.suptitle("Iris Dataset — Feature Pairplot", y=1.02, fontsize=13, fontweight="bold")
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, "pairplot.png")
    g.figure.savefig(path, dpi=100)
    plt.close("all")
    print(f"  Saved: {path}")


def save_model(pipeline, name):
    """Pickle the best model pipeline."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, "iris_model.pkl")
    with open(path, "wb") as f:
        pickle.dump({"model": pipeline, "name": name, "features": FEATURE_NAMES}, f)
    print(f"\nBest model ({name}) saved to {path}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "█" * 55)
    print("  IRIS FLOWER CLASSIFICATION — Model Training")
    print("█" * 55)

    # 1. Load data
    X, y = load_data()

    # 2. EDA plot
    print("\n[1/5] Generating exploratory plots …")
    plot_pairplot(X, y)

    # 3. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"      Train: {len(X_train)}  |  Test: {len(X_test)}")

    # 4. Train & compare
    print("\n[2/5] Training and evaluating classifiers …")
    classifiers = build_classifiers()
    results = evaluate_classifiers(classifiers, X_train, X_test, y_train, y_test)

    # 5. Pick best by test accuracy
    best_name = max(results, key=lambda n: results[n]["test_acc"])
    best      = results[best_name]
    print(f"\nBest model: {best_name}  (test acc = {best['test_acc']:.4f})")

    # 6. Detailed report for best model
    print("\n[3/5] Classification report for best model …")
    print(classification_report(
        y_test, best["y_pred"],
        target_names=list(SPECIES_MAP.values())
    ))

    # 7. Plots
    print("[4/5] Generating plots …")
    plot_confusion_matrix(y_test, best["y_pred"], best_name)
    plot_accuracy_comparison(results)
    plot_feature_importance(best["pipeline"])

    # 8. Save model
    print("[5/5] Saving best model …")
    save_model(best["pipeline"], best_name)

    print("\nTraining complete! Run  streamlit run app.py  to launch the app.\n")


if __name__ == "__main__":
    main()
