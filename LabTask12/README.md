# Lab 12: Flask insurance predictor

**Dataset:** mirichoi0218/insurance (Labs 9-11), https://www.kaggle.com/datasets/mirichoi0218/insurance
**Target:** charges. **Model:** the Lab 11 LinearRegression, copied as model.pkl (saved with joblib).

## Run
Put app.py and model.pkl in the same folder.

    pip install -r requirements.txt
    python app.py

Open http://127.0.0.1:5000

## How the app loads and calls the model
1. `joblib.load` reads model.pkl once when the app starts.
2. The form sends six values to the server.
3. The server checks each value and returns a message with status 400 if one is wrong.
4. Six fields become nine columns: sex and smoker become 0/1, and region becomes four 0/1 columns.
5. `model.predict` returns the estimated charges, which the page displays.

## Files
agent_prompt.md, app.py, requirements.txt, model.pkl, test_results.txt, valid_1.png, valid_2.png, invalid.png

Only load model files you trust. Code and notes generated with Claude (Anthropic), an AI agent.
