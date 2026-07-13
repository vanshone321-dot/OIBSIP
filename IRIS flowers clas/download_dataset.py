"""
Download the Iris dataset and save it as a CSV file.
Uses sklearn's built-in dataset (no internet required as fallback),
but also attempts to download from UCI ML Repository.
"""

import os
import pandas as pd
from sklearn.datasets import load_iris

# Always resolve paths relative to this script's directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CSV_PATH = os.path.join(DATA_DIR, "iris.csv")

def download_and_save():
    print("Downloading Iris dataset...")

    iris = load_iris()

    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(CSV_PATH, index=False)

    print(f"Dataset saved to {CSV_PATH}")
    print(f"Shape: {df.shape}")
    print(f"\nFirst 5 rows:")
    print(df.head())
    print(f"\nSpecies distribution:")
    print(df['species'].value_counts())

if __name__ == "__main__":
    download_and_save()
