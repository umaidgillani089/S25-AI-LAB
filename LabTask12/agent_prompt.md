# Prompt for the AI coding agent

Create a Python Flask single-page web app in one file, app.py.

Context: model.pkl is a scikit-learn LinearRegression saved with joblib. It predicts
medical insurance `charges` (dataset: Kaggle mirichoi0218/insurance).
It expects a pandas DataFrame with these columns in this order:
age, sex, bmi, children, smoker, region_northeast, region_northwest,
region_southeast, region_southwest.
Encoding: sex female=0, male=1; smoker no=0, yes=1; region is one-hot.

Requirements:
1. Load model.pkl once at startup with joblib.load.
2. Show fields for age, sex, bmi, children, smoker and region, a Predict button,
   and a clearly visible prediction.
3. Validate on the server: age whole number 18-64, bmi 15-54, children whole number 0-5,
   and sex, smoker, region must be one of the listed choices.
4. For invalid or missing input, show a helpful message with HTTP status 400, never a
   traceback. Keep the typed values in the form.
5. If the model returns a negative value, say it cannot give a reliable estimate.
6. Run on 127.0.0.1:5000 with debug off. No API keys or external services.
7. Keep the code short with simple comments. Also give requirements.txt.
