import joblib, pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)
M = joblib.load("model.joblib")
# name: (label, min, max)
NUMBERS = {"age": ("Age (years)", 18, 82),
           "avg_glucose_level": ("Average glucose (mg/dL)", 55, 300),
           "bmi": ("BMI", 14, 60)}
CHOICES = {c: list(e.classes_) for c, e in M["encoders"].items()}
YESNO = {"hypertension": "High blood pressure", "heart_disease": "Heart disease"}


@app.route("/", methods=["GET", "POST"])
def home():
    results, error = None, None
    if request.method == "POST":
        try:
            row = {}
            for k, (label, lo, hi) in NUMBERS.items():
                v = float(request.form[k])
                if not lo <= v <= hi:
                    raise ValueError(f"{label} must be between {lo} and {hi}.")
                row[k] = min(v, M["caps"].get(k, v))
            for k, enc in M["encoders"].items():
                row[k] = enc.transform([request.form[k]])[0]
            for k in YESNO:
                row[k] = int(request.form[k] == "Yes")
            x = M["scaler"].transform(pd.DataFrame([row])[M["columns"]])
            results = [(n, bool(m.predict(x)[0]), M["stats"][n]) for n, m in M["models"].items()]
        except (ValueError, KeyError) as e:
            error = str(e)
    return render_template("index.html", numbers=NUMBERS, choices=CHOICES, yesno=YESNO,
                           form=request.form, results=results, error=error)


if __name__ == "__main__":
    app.run(debug=False)
