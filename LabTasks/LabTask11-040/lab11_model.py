# Lab 11: train, evaluate and save a regression model
# Keep insurance_processed.csv in the same folder.
# Needs: pip install pandas scikit-learn joblib
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("insurance_processed.csv")   # processed data from Lab 10

# 1. Select inputs (X) and target (y)
X = df.drop(columns="charges")
y = df["charges"]

# 2. 80/20 split (random_state gives the same split every run)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
print("Training rows:", len(X_train))
print("Testing rows :", len(X_test))

# 3. Train on the training data only
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Predict the test data
predictions = model.predict(X_test)

# 5. Evaluate on the test data
mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)
print("\nTEST RESULTS")
print(f"MAE : {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2  : {r2:.4f}")

print("\nSample predictions")
sample = pd.DataFrame({"actual": y_test.values[:5], "predicted": predictions[:5]})
print(sample.round(2).to_string(index=False))

print("\nCoefficients")
for name, value in zip(X.columns, model.coef_):
    print(f"{name:18s}{value:12.2f}")

# 6. Save the model, load it again and use it
joblib.dump(model, "insurance_model.joblib")
loaded = joblib.load("insurance_model.joblib")
again = loaded.predict(X_test)
print("\nLoaded model gives same predictions:", bool((again == predictions).all()))
print("Loaded model, first test row:", round(float(loaded.predict(X_test.head(1))[0]), 2))
