# Car Price Prediction with Machine Learning



Predict used car selling prices using machine learning regression models trained on CarDekho dataset.

---

## 📁 Project Structure

```
car_price_prediction/
├── data/
│   └── car_data.csv              # CarDekho used cars dataset
├── models/
│   └── best_random_forest.pkl    # Saved trained model
├── outputs/
│   ├── 01_selling_price_distribution.png
│   ├── 02_correlation_heatmap.png
│   ├── 03_price_by_category.png
│   ├── 04_scatter_plots.png
│   ├── 05_feature_importance.png
│   ├── 06_actual_vs_predicted.png
│   ├── 07_model_comparison.png
│   ├── model_results.csv
│   └── summary.txt
├── car_price_prediction.py       # Main script
├── requirements.txt              # Dependencies
└── README.md                     # This file
```

---

## 🚀 How to Run

### Step 1: Install Dependencies

Open your terminal (Command Prompt or PowerShell) and navigate to the project folder:

```bash
cd "C:\Users\harsh\OneDrive\Desktop\study\Python programming and project\Python project\data analysis\car price pr\car_price_prediction"
```

Install required packages:

```bash
pip install -r requirements.txt
```

**Note:** If `xgboost` fails to install, that's okay — the script will skip it and use the other 5 models.

---

### Step 2: Run the Script

```bash
python car_price_prediction.py
```

**Expected runtime:** ~30-60 seconds

**Output:** 
- Terminal will display model training progress and results
- 7 visualization plots saved to `outputs/`
- Trained model saved to `models/best_random_forest.pkl`
- Summary report saved to `outputs/summary.txt`

---

## 📊 What the Script Does

1. **Loads Dataset** — 301 used cars from CarDekho with 9 features
2. **Exploratory Data Analysis (EDA)** — Generates 4 visualization plots
3. **Feature Engineering** — Creates `Car_Age` feature, encodes categorical variables
4. **Trains 5-6 Models:**
   - Linear Regression
   - Ridge Regression
   - Lasso Regression
   - Random Forest ⭐ (Best performer)
   - Gradient Boosting
   - XGBoost (optional — if installed)
5. **Hyperparameter Tuning** — GridSearchCV on Random Forest
6. **Evaluation** — R² Score, MAE, RMSE, Cross-Validation
7. **Saves Results** — Model, plots, metrics CSV, summary text

---

## 📈 Expected Results

**Best Model:** Random Forest Regressor (after tuning)
- **R² Score:** ~0.96 (96% variance explained)
- **MAE:** ~0.64 Lakhs
- **RMSE:** ~0.96 Lakhs

**Most Important Feature:** `Present_Price` (~88% importance)

---

## 🔧 Troubleshooting

### "Import 'xgboost' could not be resolved"
This is a **VS Code warning only** — the script handles missing XGBoost gracefully. You can:
- **Ignore it** (script runs fine without XGBoost)
- **Install XGBoost:** `pip install xgboost`
- **Or suppress the warning** by adding this comment above line 22:
  ```python
  # type: ignore
  ```

### "ModuleNotFoundError: No module named 'pandas'"
Run: `pip install -r requirements.txt`

### "FileNotFoundError: car_data.csv"
Make sure `data/car_data.csv` exists. If not, run the download script first:
```bash
cd ..
python download_data.py
cd car_price_prediction
```

---

## 📦 Dataset Features

| Feature | Type | Description |
|---------|------|-------------|
| `Car_Name` | String | Car model name (dropped in modeling) |
| `Year` | Integer | Year of manufacture (converted to Car_Age) |
| `Selling_Price` | Float | **Target variable** — actual selling price (Lakhs) |
| `Present_Price` | Float | Current ex-showroom price (Lakhs) |
| `Driven_kms` | Integer | Total kilometers driven |
| `Fuel_Type` | Category | Petrol / Diesel / CNG |
| `Selling_type` | Category | Dealer / Individual |
| `Transmission` | Category | Manual / Automatic |
| `Owner` | Integer | Number of previous owners (0, 1, or 3) |

---

## 🎓 Learning Outcomes

- Data loading and exploration with pandas
- Data visualization with matplotlib and seaborn
- Feature engineering (creating Car_Age, label encoding)
- Training multiple regression models
- Hyperparameter tuning with GridSearchCV
- Model evaluation and comparison
- Saving trained models with joblib

---

## 📝 Citation

Dataset source: [CarDekho](https://www.cardekho.com) (used cars marketplace)

**AICTE OASIS INFOBYTE Internship Program — Task 3**

---

**Author:** Harsh  
**Date:** July 2026
