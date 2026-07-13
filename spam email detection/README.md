# Email Spam Detector

This project builds an email/SMS spam detector using Python and Machine Learning. It automatically downloads a dataset, preprocesses text messages, trains a Naive Bayes classifier, and generates visual analytics to assess the performance of the model.

## Features

- **Automated Data Download**: Automatically downloads the standard SMS Spam Collection dataset from the UCI Machine Learning Repository.
- **Data Preprocessing**: Converts text data into numerical features using `CountVectorizer` (Bag-of-Words model).
- **Machine Learning Model**: Trains a `MultinomialNB` (Naive Bayes) classifier which is highly effective for text classification.
- **Graph Analysis**: Generates visualizations to help understand the data and the model's performance:
  - `spam_distribution.png`: Shows the class imbalance between spam and non-spam (ham).
  - `confusion_matrix.png`: A heatmap displaying the True Positives, True Negatives, False Positives, and False Negatives of the model's predictions.

## Requirements

Ensure you have Python installed. Install the required libraries using pip:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn requests
```

## Usage

Simply run the script:

```bash
python spam_detector.py
```

### What happens when you run it?
1. The script downloads `smsspamcollection.zip` into the `data` directory and extracts it.
2. It loads the dataset into a pandas DataFrame and performs basic Exploratory Data Analysis (EDA), printing stats to the console.
3. It generates and saves `spam_distribution.png`.
4. The text messages are vectorized and split into training (80%) and testing (20%) sets.
5. A Multinomial Naive Bayes model is trained on the training set.
6. The model is evaluated on the test set, outputting the accuracy (typically ~99%) and a classification report.
7. Finally, it generates and saves `confusion_matrix.png`.

## Results
The trained Naive Bayes classifier typically achieves over **99% accuracy** on this dataset, effectively distinguishing between normal messages (ham) and spam messages.
