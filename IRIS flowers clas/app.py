"""
Iris Flower Classification — Interactive Streamlit App
=======================================================
Run with:  streamlit run app.py
"""

import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Iris Flower Classifier",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Constants ────────────────────────────────────────────────────────────────
SPECIES      = ["Setosa", "Versicolor", "Virginica"]
SPECIES_EMOJI = {"Setosa": "🌼", "Versicolor": "🌺", "Virginica": "🌷"}
SPECIES_COLOR = {"Setosa": "#4C72B0", "Versicolor": "#DD8452", "Virginica": "#55A868"}
FEATURE_NAMES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "iris_model.pkl")
DATA_PATH  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",   "iris.csv")

# ─── Species descriptions ─────────────────────────────────────────────────────
DESCRIPTIONS = {
    "Setosa": (
        "**Iris Setosa** is the smallest of the three species. "
        "It has very short, narrow petals and is easily distinguishable "
        "from the other two species. Found in arctic and subarctic regions."
    ),
    "Versicolor": (
        "**Iris Versicolor** (Blue Flag Iris) is a medium-sized species "
        "with blue-violet flowers. It grows in wet meadows and along "
        "stream banks in North America."
    ),
    "Virginica": (
        "**Iris Virginica** (Virginia Iris) has the largest petals of the "
        "three species. It features blue-violet to white flowers and thrives "
        "in swampy areas of the eastern United States."
    ),
}

# ─── Load model & data ────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            obj = pickle.load(f)
        return obj["model"], obj["name"]
    return None, None


@st.cache_data
def load_data():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=FEATURE_NAMES)
    df["species"] = [SPECIES[t] for t in iris.target]
    return df


model, model_name = load_model()
df = load_data()

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/41/"
        "Iris_versicolor_3.jpg/320px-Iris_versicolor_3.jpg",
        caption="Iris Versicolor",
        use_container_width=True,
    )
    st.markdown("## 🌸 Iris Classifier")
    st.markdown(
        "Adjust the flower measurements below and the model will "
        "predict the species in real time."
    )
    st.divider()

    st.markdown("### 📐 Flower Measurements")
    sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.8, 0.1)
    sepal_width  = st.slider("Sepal Width (cm)",  2.0, 4.5, 3.0, 0.1)
    petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 4.35, 0.1)
    petal_width  = st.slider("Petal Width (cm)",  0.1, 2.5, 1.3, 0.1)

    st.divider()
    if model_name:
        st.caption(f"Model: **{model_name}**")
    else:
        st.warning("Model not found. Run `python train.py` first.")

# ─── Main layout ─────────────────────────────────────────────────────────────
st.title("🌸 Iris Flower Classification")
st.markdown(
    "A machine learning app that classifies iris flowers into **Setosa**, "
    "**Versicolor**, or **Virginica** based on their sepal and petal measurements."
)
st.divider()

tab1, tab2, tab3 = st.tabs(["🔍 Predict", "📊 Dataset Explorer", "📈 Visualizations"])

# ══════════════════════════════════════════════════════════════════
# TAB 1 — Prediction
# ══════════════════════════════════════════════════════════════════
with tab1:
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.subheader("Your Measurements")
        meas_df = pd.DataFrame(
            {
                "Feature": FEATURE_NAMES,
                "Value":   [sepal_length, sepal_width, petal_length, petal_width],
            }
        )
        st.dataframe(meas_df, hide_index=True, use_container_width=True)

        st.button("🌸 Classify Now", type="primary", use_container_width=True,
                  help="Predictions update automatically as you move the sliders")

    with col_right:
        st.subheader("Prediction Result")

        if model is None:
            st.error("No trained model found. Please run `python train.py` first.")
        else:
            X_input = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
            prediction     = model.predict(X_input)[0]
            probabilities  = model.predict_proba(X_input)[0]

            # Always build capitalize_map first so it's available everywhere below
            capitalize_map = {s.lower(): s for s in SPECIES}

            # Map numeric prediction to name if needed
            if isinstance(prediction, (int, np.integer)):
                species_name = SPECIES[int(prediction)]
            else:
                # e.g. "setosa" → "Setosa"
                raw = str(prediction).strip().lower()
                species_name = capitalize_map.get(raw, raw.capitalize())

            emoji = SPECIES_EMOJI.get(species_name, "🌸")
            color = SPECIES_COLOR.get(species_name, "#888")

            st.markdown(
                f"""
                <div style="
                    background-color:{color}22;
                    border-left: 5px solid {color};
                    padding: 20px 24px;
                    border-radius: 8px;
                    margin-bottom: 16px;
                ">
                    <h2 style="margin:0; color:{color};">{emoji} {species_name}</h2>
                    <p style="margin:6px 0 0; color:#555; font-size:14px;">
                        Predicted Species
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(DESCRIPTIONS.get(species_name, ""))

            st.markdown("#### Confidence Scores")
            # Build prob_df — model classes may be strings (lowercase) not ints
            # so we map predict_proba columns to display names safely
            raw_classes = [str(c) for c in model.classes_]
            class_to_species = {c.lower(): s for c, s in zip(raw_classes,
                                [capitalize_map.get(c.lower(), c.capitalize())
                                 for c in raw_classes])}
            display_species = [class_to_species.get(c.lower(), c.capitalize())
                               for c in raw_classes]

            prob_df = pd.DataFrame(
                {"Species": display_species, "Probability": probabilities}
            ).sort_values("Probability", ascending=False)

            for _, row in prob_df.iterrows():
                sp = row["Species"]
                # Guard: species might not be in dict if model has unexpected labels
                sp_emoji = SPECIES_EMOJI.get(sp, "🌸")
                sp_color = SPECIES_COLOR.get(sp, "#888")
                st.markdown(
                    f"**{sp_emoji} {sp}**  "
                    f"`{row['Probability']*100:.1f}%`"
                )
                st.progress(float(row["Probability"]))

# ══════════════════════════════════════════════════════════════════
# TAB 2 — Dataset Explorer
# ══════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Iris Dataset")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Samples", len(df))
    col2.metric("Features",      len(FEATURE_NAMES))
    col3.metric("Species",       df["species"].nunique())

    st.markdown("#### Filter by Species")
    selected_species = st.multiselect(
        "Select species to display",
        options=SPECIES,
        default=SPECIES,
    )

    filtered = df[df["species"].str.lower().isin([s.lower() for s in selected_species])]
    st.dataframe(filtered, use_container_width=True, height=300)

    st.markdown("#### Summary Statistics")
    st.dataframe(
        filtered[FEATURE_NAMES].describe().round(3),
        use_container_width=True,
    )

# ══════════════════════════════════════════════════════════════════
# TAB 3 — Visualizations
# ══════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Data Visualizations")

    viz_col1, viz_col2 = st.columns(2)

    # Plot 1 — Feature distributions
    with viz_col1:
        st.markdown("#### Feature Distributions by Species")
        feature_choice = st.selectbox("Select feature", FEATURE_NAMES)
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for sp in SPECIES:
            subset = df[df["species"].str.lower() == sp.lower()][feature_choice]
            ax.hist(subset, bins=15, alpha=0.6,
                    label=sp, color=SPECIES_COLOR[sp], edgecolor="white")
        ax.set_xlabel(feature_choice)
        ax.set_ylabel("Count")
        ax.set_title(f"Distribution of {feature_choice}")
        ax.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # Plot 2 — Scatter plot
    with viz_col2:
        st.markdown("#### Scatter Plot")
        c1, c2 = st.columns(2)
        x_feat = c1.selectbox("X axis", FEATURE_NAMES, index=0)
        y_feat = c2.selectbox("Y axis", FEATURE_NAMES, index=2)

        fig2, ax2 = plt.subplots(figsize=(5, 3.5))
        for sp in SPECIES:
            subset = df[df["species"].str.lower() == sp.lower()]
            ax2.scatter(
                subset[x_feat], subset[y_feat],
                label=sp, color=SPECIES_COLOR[sp], alpha=0.7, s=40, edgecolors="white"
            )
        # Plot user's input point
        user_x = {"sepal length (cm)": sepal_length,
                   "sepal width (cm)":  sepal_width,
                   "petal length (cm)": petal_length,
                   "petal width (cm)":  petal_width}
        ax2.scatter(user_x[x_feat], user_x[y_feat],
                    color="red", s=150, marker="*", zorder=5, label="Your input")
        ax2.set_xlabel(x_feat)
        ax2.set_ylabel(y_feat)
        ax2.set_title(f"{x_feat} vs {y_feat}")
        ax2.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    # Plot 3 — Box plots
    st.markdown("#### Box Plots — All Features")
    fig3, axes = plt.subplots(1, 4, figsize=(14, 4))
    palette = {sp: SPECIES_COLOR[sp] for sp in SPECIES}

    plot_df = df.copy()
    plot_df["species"] = plot_df["species"].str.lower().str.capitalize()  # normalise to Title Case

    for ax, feat in zip(axes, FEATURE_NAMES):
        for i, sp in enumerate(SPECIES):
            vals = plot_df[plot_df["species"] == sp][feat]
            bp = ax.boxplot(vals, positions=[i], widths=0.5,
                            patch_artist=True,
                            boxprops=dict(facecolor=SPECIES_COLOR[sp], alpha=0.7),
                            medianprops=dict(color="black", linewidth=2),
                            whiskerprops=dict(color=SPECIES_COLOR[sp]),
                            capprops=dict(color=SPECIES_COLOR[sp]),
                            flierprops=dict(markerfacecolor=SPECIES_COLOR[sp],
                                            marker="o", markersize=4))
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(SPECIES, rotation=15, fontsize=8)
        ax.set_title(feat, fontsize=9)
        ax.set_ylabel("cm", fontsize=8)

    fig3.suptitle("Feature Box Plots by Species", fontsize=12, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)

    # Plot 4 — Correlation heatmap
    st.markdown("#### Correlation Heatmap")
    fig4, ax4 = plt.subplots(figsize=(6, 4))
    corr = df[FEATURE_NAMES].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                square=True, linewidths=0.5, ax=ax4)
    ax4.set_title("Feature Correlation Matrix", fontsize=12, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig4)
    plt.close(fig4)

    # Show pre-generated plots if they exist
    PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
    if os.path.exists(PLOT_DIR):
        plot_files = {
            os.path.join(PLOT_DIR, "pairplot.png"):          "Feature Pairplot",
            os.path.join(PLOT_DIR, "model_comparison.png"):   "Model Accuracy Comparison",
            os.path.join(PLOT_DIR, "feature_importance.png"): "Feature Importances",
        }
        for path, title in plot_files.items():
            if os.path.exists(path):
                st.markdown(f"#### {title}")
                st.image(path, use_container_width=True)

# ─── Footer ──────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<div style='text-align:center; color:#888; font-size:13px;'>"
    "Iris Flower Classification · AICTE OASIS INFOBYTE SIP Task · "
    "Built with Streamlit & scikit-learn"
    "</div>",
    unsafe_allow_html=True,
)
