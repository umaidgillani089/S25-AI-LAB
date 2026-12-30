"""Titanic: EDA, preprocessing, four classifiers.  Run: python titanic_train.py
Needs train.csv (Kaggle Titanic) in the same folder."""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ---------- 1. Load and inspect ----------
df = pd.read_csv("train.csv")
print("HEAD\n", df.head().to_string())
print("\nTAIL\n", df.tail().to_string())
print("\nSHAPE:", df.shape)
print("COLUMNS:", list(df.columns))
print("\nDATA TYPES\n", df.dtypes)
print("\nMISSING VALUES\n", df.isnull().sum())
print("\nDUPLICATE ROWS:", df.duplicated().sum())

target = "Survived"
numeric = ["Age", "SibSp", "Parch", "Fare"]
categorical = ["Pclass", "Sex", "Embarked"]
features = numeric + categorical
print("\nTARGET:", target, "\nFEATURES:", features)

# ---------- 2. EDA ----------
print("\nTARGET COUNTS\n", df[target].value_counts())
print("\nSURVIVAL RATE BY SEX\n", df.groupby("Sex")[target].mean().round(3))
print("\nSURVIVAL RATE BY CLASS\n", df.groupby("Pclass")[target].mean().round(3))

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
df[target].value_counts().sort_index().plot.bar(ax=axes[0], title="Survived (0 = no, 1 = yes)")
df.groupby("Sex")[target].mean().plot.bar(ax=axes[1], title="Survival rate by sex")
df.groupby("Pclass")[target].mean().plot.bar(ax=axes[2], title="Survival rate by class")
plt.tight_layout()
plt.savefig("eda_plots.png", dpi=130)

# ---------- 3. Split FIRST, so test data stays unseen ----------
X_train, X_test, y_train, y_test = train_test_split(
    df[features], df[target], test_size=0.2, random_state=42, stratify=df[target])
print("\nTRAIN ROWS:", len(X_train), " TEST ROWS:", len(X_test))

# Preprocessing learns medians, modes and categories from training data only
preprocess = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), numeric),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical),
])

# ---------- 4. Train four models ----------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
    "SVM": SVC(kernel="rbf", C=1.0, gamma="scale"),
}
results, pipelines = {}, {}
for name, model in models.items():
    pipe = Pipeline([("preprocess", clone(preprocess)), ("model", model)])
    pipe.fit(X_train, y_train)
    results[name] = accuracy_score(y_test, pipe.predict(X_test))
    pipelines[name] = pipe

# ---------- 5. Compare and save the best ----------
table = pd.DataFrame({"Model": results.keys(), "Test accuracy": results.values()})
table = table.sort_values("Test accuracy", ascending=False)
print("\nMODEL COMPARISON\n", table.to_string(index=False, float_format="%.4f"))
table.to_csv("comparison_table.csv", index=False)

best = table.iloc[0]["Model"]
best_pred = pipelines[best].predict(X_test)
print("\nBEST ON THIS TEST SPLIT:", best)
print("CONFUSION MATRIX (rows = actual, columns = predicted)")
print(confusion_matrix(y_test, best_pred))
print(classification_report(y_test, best_pred, digits=3))

joblib.dump(pipelines[best], "titanic_pipeline.joblib")
reloaded = joblib.load("titanic_pipeline.joblib")
print("Reloaded pipeline matches:", bool((reloaded.predict(X_test) == best_pred).all()))
