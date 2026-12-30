# Lab 9: load and explore a dataset (no model training)
# Keep insurance.csv in the same folder as this file.
import pandas as pd

df = pd.read_csv("insurance.csv")          # read CSV into a DataFrame

print("HEAD (first 5 rows)")
print(df.head().to_string())

print("\nTAIL (last 5 rows)")
print(df.tail().to_string())

print("\nSHAPE (rows, columns):", df.shape)
print("\nCOLUMNS:", list(df.columns))

target = "charges"                         # the column we want to predict
features = [col for col in df.columns if col != target]   # input columns

print("\nPrediction target:", target)
print("Candidate features:", features)
