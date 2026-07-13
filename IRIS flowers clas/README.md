# 🌸 Iris Flower Classification

> **AICTE OASIS INFOBYTE SIP — Machine Learning Task**

A complete end-to-end machine learning project that trains multiple classifiers to identify iris flower species (**Setosa**, **Versicolor**, **Virginica**) from their sepal and petal measurements, with an interactive Streamlit web app for real-time predictions.

---

## 📋 Problem Statement

The Iris dataset contains measurements of 150 iris flowers from three species. The goal is to build a machine learning model that can learn from these measurements and correctly classify a flower given its:

| Feature | Description |
|---|---|
| Sepal Length | Length of the sepal in cm |
| Sepal Width | Width of the sepal in cm |
| Petal Length | Length of the petal in cm |
| Petal Width | Width of the petal in cm |

---

## 🌺 Species

| Species | Description |
|---|---|
| 🌼 **Setosa** | Smallest petals, easily separable |
| 🌺 **Versicolor** | Medium-sized, blue-violet flowers |
| 🌷 **Virginica** | Largest petals, swampy habitats |

---

## 🗂️ Project Structure

```
IRIS flowers clas/
│
├── app.py                  # Streamlit interactive web app
├── train.py                # Model training with 6 classifiers
├── download_dataset.py     # Dataset download & CSV export
├── requirements.txt        # Python dependencies
├── README.md               # This file
│
├── data/
│   └── iris.csv            # Dataset (auto-generated)
│
├── models/
│   └── iris_model.pkl      # Best trained model (auto-generated)
│
└── plots/
    ├── pairplot.png              # Feature pairplot
    ├── model_comparison.png      # Accuracy comparison chart
    ├── feature_importance.png    # Feature importances
    └── confusion_<model>.png     # Confusion matrix
```

---

## 🚀 Quick Start

### 1. Clone / open the project

```bash
cd "IRIS flowers clas"
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

```bash
python download_dataset.py
```

This saves the Iris dataset to `data/iris.csv`.

### 4. Train the model

```bash
python train.py
```

This will:
- Train and compare **6 classifiers** with 5-fold cross-validation
- Print accuracy metrics and a classification report
- Save plots to the `plots/` folder
- Save the best model to `models/iris_model.pkl`

### 5. Launch the web app

```bash
streamlit run app.py
```

Open your browser to **http://localhost:8501**

---

## 🤖 Models Compared

| Model | Notes |
|---|---|
| Logistic Regression | Fast, interpretable baseline |
| K-Nearest Neighbors | Distance-based classifier |
| Support Vector Machine | RBF kernel, high accuracy |
| Decision Tree | Visual, interpretable |
| **Random Forest** | Ensemble, best overall |
| Gradient Boosting | Boosted ensemble |

All models are wrapped in a `Pipeline` with `StandardScaler` for automatic feature scaling.

---

## 📊 App Features

### 🔍 Predict Tab
- Adjust 4 sliders (sepal/petal length & width)
- Instant species prediction
- Confidence scores with progress bars
- Species description

### 📊 Dataset Explorer Tab
- Filter dataset by species
- View summary statistics

### 📈 Visualizations Tab
- Feature distribution histograms
- Interactive scatter plot (with your input marked as ★)
- Box plots for all features
- Correlation heatmap
- Pre-generated pairplot and model comparison charts

---

## 📈 Results

Typical accuracy on this dataset:

| Model | CV Accuracy | Test Accuracy |
|---|---|---|
| SVM | ~98% | ~97–100% |
| Random Forest | ~97% | ~97–100% |
| Logistic Regression | ~96% | ~97% |
| KNN | ~96% | ~97% |
| Gradient Boosting | ~96% | ~97% |
| Decision Tree | ~95% | ~93–97% |

---

## 🗃️ Dataset

The [Iris dataset](https://archive.ics.uci.edu/ml/datasets/iris) was introduced by statistician Ronald Fisher in 1936. It contains:

- **150 samples** (50 per species)
- **4 features** per sample
- **3 classes** (species)

The dataset is available directly via `sklearn.datasets.load_iris()` or from the [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/iris).

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| `scikit-learn` | ML models, evaluation metrics |
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Plotting |
| `seaborn` | Statistical visualizations |
| `streamlit` | Interactive web app |

---

## 📸 Screenshots

After running `train.py` and `streamlit run app.py`, the app looks like:

- **Predict tab** — sliders on the left, prediction result and confidence on the right
- **Dataset Explorer** — filterable table + summary stats
- **Visualizations** — histograms, scatter plot, box plots, correlation heatmap

---

## 👤 Author

Built as part of the **AICTE OASIS INFOBYTE Summer Internship Program (SIP)**
