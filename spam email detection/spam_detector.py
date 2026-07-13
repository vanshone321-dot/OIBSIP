import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import urllib.request
import zipfile
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def download_and_extract_data(url, zip_path, extract_dir):
    if not os.path.exists(extract_dir):
        os.makedirs(extract_dir)
    if not os.path.exists(os.path.join(extract_dir, 'SMSSpamCollection')):
        print("Downloading dataset...")
        urllib.request.urlretrieve(url, zip_path)
        print("Extracting dataset...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        print("Download and extraction complete.")
    else:
        print("Dataset already exists.")

def main():
    data_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    zip_path = "smsspamcollection.zip"
    extract_dir = "data"
    
    download_and_extract_data(data_url, zip_path, extract_dir)
    
    # Load dataset
    data_file = os.path.join(extract_dir, "SMSSpamCollection")
    df = pd.read_csv(data_file, sep='\t', header=None, names=['label', 'message'])
    
    # Basic EDA
    print(df.head())
    print("\nDataset Info:")
    print(df.info())
    print("\nValue Counts:")
    print(df['label'].value_counts())
    
    # 1. Distribution Chart
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x='label', palette='Set2')
    plt.title("Distribution of Spam vs Ham")
    plt.xlabel("Label")
    plt.ylabel("Count")
    plt.savefig('spam_distribution.png')
    plt.close()
    print("Saved distribution chart as spam_distribution.png")
    
    # Preprocessing
    df['label_num'] = df.label.map({'ham': 0, 'spam': 1})
    
    X = df['message']
    y = df['label_num']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Vectorization
    vectorizer = CountVectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Model Training
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    
    # Predictions
    y_pred = model.predict(X_test_vec)
    
    # Evaluation
    print("\nAccuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    
    # 2. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.savefig('confusion_matrix.png')
    plt.close()
    print("Saved confusion matrix as confusion_matrix.png")
    
    # Save Model and Vectorizer
    joblib.dump(model, 'model.pkl')
    joblib.dump(vectorizer, 'vectorizer.pkl')
    print("Saved model and vectorizer to disk.")

if __name__ == "__main__":
    main()
