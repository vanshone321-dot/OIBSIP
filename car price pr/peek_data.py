import pandas as pd
df = pd.read_csv('car_price_prediction/data/car_data.csv')
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head(3).to_string())
print("\nDtypes:\n", df.dtypes)
