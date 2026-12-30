# Lab 10: EDA and preprocessing (dataset: mirichoi0218/insurance, same as Lab 9)
# Keep insurance.csv in the same folder. Needs: pip install pandas matplotlib
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("insurance.csv")               # raw data (never overwritten)

# ---------- 1. EDA report ----------
print("SHAPE:", df.shape)
print("\nCOLUMNS:", list(df.columns))
print("\nINFO:")
df.info()
print("\nDESCRIBE:")
print(df.describe().round(2).to_string())
print("\nMISSING VALUES:")
print(df.isnull().sum())
print("\nDUPLICATE ROWS:", df.duplicated().sum())

# ---------- 2. Plots ----------
plt.figure(figsize=(11, 4))
plt.subplot(1, 2, 1)
plt.hist(df["charges"], bins=30, edgecolor="black")
plt.title("Distribution of charges")
plt.xlabel("charges")
plt.ylabel("number of people")

plt.subplot(1, 2, 2)
groups = [df[df["smoker"] == "no"]["charges"], df[df["smoker"] == "yes"]["charges"]]
plt.boxplot(groups)
plt.xticks([1, 2], ["non-smoker", "smoker"])
plt.title("Charges by smoking status")
plt.ylabel("charges")
plt.tight_layout()
plt.savefig("eda_plot.png", dpi=150)

# ---------- 3. Cleaning (on a copy) ----------
clean = df.copy()
rows_before = len(clean)

# a) remove exact duplicate rows
clean = clean.drop_duplicates().reset_index(drop=True)

# b) missing values: median for numbers, most common value for text
for col in clean.columns:
    if clean[col].isnull().any():
        if pd.api.types.is_numeric_dtype(clean[col]):
            clean[col] = clean[col].fillna(clean[col].median())
        else:
            clean[col] = clean[col].fillna(clean[col].mode()[0])

# c) correct data types: text labels become categories
for col in ["sex", "smoker", "region"]:
    clean[col] = clean[col].astype("category")

# d) encode categorical columns as numbers
clean["sex"] = clean["sex"].map({"female": 0, "male": 1}).astype(int)
clean["smoker"] = clean["smoker"].map({"no": 0, "yes": 1}).astype(int)
clean = pd.get_dummies(clean, columns=["region"], dtype=int)   # one-hot

# ---------- 4. Save and verify ----------
clean.to_csv("insurance_processed.csv", index=False)
print("\nROWS BEFORE:", rows_before)
print("ROWS AFTER :", len(clean))
print("MISSING AFTER:", clean.isnull().sum().sum())
print("DUPLICATES AFTER:", clean.duplicated().sum())
print("\nPROCESSED DATA TYPES:")
print(clean.dtypes)
print("\nPROCESSED HEAD:")
print(clean.head().to_string())
