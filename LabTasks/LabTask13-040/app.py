"""Flask app for the saved Titanic pipeline.  Run: python app.py"""
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)
pipeline = joblib.load(Path(__file__).with_name("titanic_pipeline.joblib"))

# number fields: label, type, lowest, highest
NUMBERS = {
    "Age": ("Age", float, 0, 100),
    "SibSp": ("Siblings/spouses aboard", int, 0, 10),
    "Parch": ("Parents/children aboard", int, 0, 10),
    "Fare": ("Fare", float, 0, 600),
}
CHOICES = {
    "Pclass": ("Passenger class", ["1", "2", "3"]),
    "Sex": ("Sex", ["female", "male"]),
    "Embarked": ("Port (C=Cherbourg, Q=Queenstown, S=Southampton)", ["C", "Q", "S"]),
}

PAGE = """
<!doctype html>
<title>Titanic Survival Predictor</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{font-family:sans-serif;max-width:420px;margin:24px auto;padding:0 12px}
 label{display:block;margin-top:10px}
 input,select,button{width:100%;padding:8px;box-sizing:border-box}
 button{margin-top:16px}
 .ok,.bad{padding:12px;margin-top:16px;font-weight:bold}
 .ok{background:#dff3df;color:#145214}.bad{background:#fde2e2;color:#8a1111}
</style>
<h2>Titanic Survival Predictor</h2>
<form method="post" novalidate>
 {% for key, (label, kind, low, high) in numbers.items() %}
 <label>{{ label }} ({{ low }}-{{ high }})
  <input type="number" step="any" name="{{ key }}" value="{{ f.get(key, '') }}"></label>
 {% endfor %}
 {% for key, (label, options) in choices.items() %}
 <label>{{ label }}
  <select name="{{ key }}">
   <option value="">-- choose --</option>
   {% for o in options %}<option {{ 'selected' if f.get(key) == o }}>{{ o }}</option>{% endfor %}
  </select></label>
 {% endfor %}
 <button>Predict</button>
</form>
{% if result %}<div class="ok">{{ result }}</div>{% endif %}
{% if error %}<div class="bad">{{ error }}</div>{% endif %}
"""


def read_passenger(form):
    """Validate the form and build a one-row table with the training column names."""
    row, errors = {}, []
    for key, (label, kind, low, high) in NUMBERS.items():
        try:
            row[key] = kind(form.get(key, ""))
            if not low <= row[key] <= high:
                raise ValueError
        except ValueError:
            word = "a whole number" if kind is int else "a number"
            errors.append(f"{label}: enter {word} from {low} to {high}.")
    for key, (label, options) in CHOICES.items():
        value = form.get(key, "")
        if value not in options:
            errors.append(f"{key}: choose {', '.join(options)}.")
        row[key] = int(value) if key == "Pclass" and value in options else value
    if errors:
        raise ValueError(" ".join(errors))
    return pd.DataFrame([row])


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    status = 200
    if request.method == "POST":
        try:
            passenger = read_passenger(request.form)
            # the pipeline does imputation, scaling, encoding and prediction
            survived = pipeline.predict(passenger)[0]
            result = "Prediction: Survived" if survived == 1 else "Prediction: Did not survive"
        except ValueError as e:
            error, status = f"Invalid input. {e}", 400
    return render_template_string(PAGE, numbers=NUMBERS, choices=CHOICES, f=request.form,
                                  result=result, error=error), status


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
