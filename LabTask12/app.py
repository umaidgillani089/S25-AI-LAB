"""Lab 12: Flask app for the insurance model.  Run: python app.py"""
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)
model = joblib.load(Path(__file__).with_name("model.pkl"))  # load once at startup

REGIONS = ["northeast", "northwest", "southeast", "southwest"]

PAGE = """
<!doctype html>
<title>Insurance Charge Predictor</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{font-family:sans-serif;max-width:420px;margin:30px auto;padding:0 12px}
 label{display:block;margin-top:10px}
 input,select,button{width:100%;padding:8px;box-sizing:border-box}
 button{margin-top:16px}
 .ok,.bad{padding:12px;margin-top:16px;font-weight:bold}
 .ok{background:#dff3df;color:#145214}.bad{background:#fde2e2;color:#8a1111}
</style>
<h2>Insurance Charge Predictor</h2>
<form method="post" novalidate>
 <label>Age (18-64) <input type="number" name="age" value="{{ f.get('age','') }}"></label>
 <label>BMI (15-54) <input type="number" step="any" name="bmi" value="{{ f.get('bmi','') }}"></label>
 <label>Children (0-5) <input type="number" name="children" value="{{ f.get('children','') }}"></label>
 {% for name, options in [('sex',['female','male']), ('smoker',['no','yes']), ('region',regions)] %}
 <label>{{ name|capitalize }}
  <select name="{{ name }}">
   {% for o in options %}<option {{ 'selected' if f.get(name)==o }}>{{ o }}</option>{% endfor %}
  </select></label>
 {% endfor %}
 <button>Predict</button>
</form>
{% if result %}<div class="ok">{{ result }}</div>{% endif %}
{% if error %}<div class="bad">{{ error }}</div>{% endif %}
<p><small>Classroom demo only, not a real insurance quote.</small></p>
"""


def number(form, name, kind, low, high):
    """Convert one text field to a number and check its range."""
    what = "a whole number" if kind is int else "a number"
    try:
        value = kind(form.get(name, ""))
    except ValueError:
        raise ValueError(f"{name} must be {what} from {low} to {high}.")
    if not low <= value <= high:
        raise ValueError(f"{name} must be from {low} to {high}.")
    return value


def choice(form, name, allowed):
    value = form.get(name, "")
    if value not in allowed:
        raise ValueError(f"{name} must be one of: {', '.join(allowed)}.")
    return value


def make_features(form):
    """Map the form values to the model's columns (same encoding as Lab 10)."""
    row = {
        "age": number(form, "age", int, 18, 64),
        "sex": 1 if choice(form, "sex", ["female", "male"]) == "male" else 0,
        "bmi": number(form, "bmi", float, 15, 54),
        "children": number(form, "children", int, 0, 5),
        "smoker": 1 if choice(form, "smoker", ["no", "yes"]) == "yes" else 0,
    }
    region = choice(form, "region", REGIONS)
    for r in REGIONS:
        row[f"region_{r}"] = 1 if r == region else 0
    return pd.DataFrame([row])[list(model.feature_names_in_)]  # same order as training


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    status = 200
    if request.method == "POST":
        try:
            value = model.predict(make_features(request.form))[0]
            if value < 0:
                result = "The model cannot give a reliable estimate for these values."
            else:
                result = f"Predicted charges: {value:,.2f}"
        except ValueError as e:
            error, status = f"Invalid input: {e}", 400
    return render_template_string(PAGE, f=request.form, regions=REGIONS,
                                  result=result, error=error), status


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
