# Stroke Risk Lab

A research-only web demo that runs **Logistic Regression, Random Forest and SVM** on one ten-field profile and shows where the three models agree, where they disagree, and what their test-set numbers actually mean.

Built from the MCA dissertation *Comparative Analysis of Machine Learning Algorithms for Brain Stroke Risk Prediction* (Ravi, Chaudhary Ranbir Singh University, Jind; supervisors Dr. Vishal Verma and Mr. Sonu; published in the *International Journal of Computer Science & Communication*, 17(2), 388–401, 2026).

> **Research demo only.** This is not a medical diagnosis, a clinical risk score or a substitute for professional care. A not-flagged result does not rule out a stroke. For sudden face drooping, arm weakness or trouble speaking, call your local emergency number immediately. In India, dial 112 or 108.

## What the app does

- **Results-first landing page** — the switchable model-comparison graph and the full metrics table appear before the assessment form, so a visitor sees the research findings immediately; the hero, nav, mobile menu and every section link straight to the paper or the check.
- **One profile, three reads** — the Random Forest result is shown first (best overall accuracy), followed by Logistic Regression and SVM, each with its probability, default 0.5-threshold flag and test-set metrics.
- **Consensus summary** — says plainly whether 0, 1–2 or all 3 models flagged the profile rather than hiding disagreement behind a single score.
- **Sliders synced to number inputs**, inline help, server-side validation with an accessible error summary, and three loadable example profiles.
- **Common reference ranges beside medical fields** — the form labels glucose, BMI, blood pressure, heart disease and age with plain-language adult reference guidance, and an interactive rail shows where an entered value sits. These ranges are educational context only: they are not diagnostic thresholds and are not model inputs. Values outside a reference range still score normally (subject to the study input limits).
- **Researcher and paper layer** — a dedicated paper feature with a direct IJCSC PDF link and copyable citation, plus an About section with Ravi Dhiman's public profile, GitHub, LinkedIn, portfolio and email contact.
- **Honest model comparison** — switchable bar chart and full metrics table, including stroke-class recall, stroke-class F1, false alarms and the confusion counts behind them.
- **Data transparency** — class balance before SMOTE, after SMOTE and in the untouched test set, plus the Random Forest's actual impurity-based feature importances.
- **Useful extras** — print/PDF report view, copyable citation, one-click example profiles, opt-in saved checks (up to five, stored only in the browser's `localStorage`, never sent to the server), mobile navigation, reading progress and active-section highlighting, and a JSON API.
- **No accounts, no database** — form inputs are scored in memory and are not stored on the server. No JavaScript is required to submit the form or get a result.

## Model results from the saved artifact

These figures are recomputed from `model.joblib` and `brain_stroke_dataset.csv` at app start-up using the same 80/20 stratified split (`random_state=42`) and preprocessing as `train.py`. The untouched test set has **997 records: 50 stroke and 947 no-stroke**.

| Model | Test accuracy | Stroke recall | Stroke precision | Stroke F1 | Weighted F1 | ROC-AUC | Strokes caught | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | **87.06%** | 40.00% | **16.81%** | **23.67%** | **89.46%** | 0.8183 | 20 / 50 | 99 |
| Logistic Regression | 74.82% | **80.00%** | 14.23% | 24.17% | 81.86% | **0.8435** | 40 / 50 | 241 |
| SVM | 78.44% | 54.00% | 12.33% | 20.07% | 84.15% | 0.7656 | 27 / 50 | 192 |

**How to read this:** Random Forest has the highest overall accuracy but misses 30 of the 50 stroke cases. Logistic Regression catches the most stroke cases (40 of 50) and has the best ROC-AUC, at the cost of 241 false alarms. With only 50 positive cases in the test set, one case moves stroke recall by 2 percentage points.

SVM's class call comes from its decision boundary, while the bar shows its Platt-scaled probability; the two can disagree for individual profiles.

### Notes on the research record

These points are worth knowing when comparing the app with the dissertation and paper:

- **Random Forest "recall" and "F1".** Some passages describe RF as having recall 87.06% and F1 89.46%. In the saved artifact those are the weighted/overall figures; RF's stroke-class recall is 40.00% and its stroke-class F1 is 23.67%. The dissertation's own Table 5.2 correctly shows RF stroke-class precision 0.17 and recall 0.40, which agrees with the artifact. The app always labels stroke-class and weighted metrics separately.
- **Feature importance order.** The saved RF ranks age (40.26%), smoking status (12.33%) and work type (12.31%) first, with average glucose 5th (9.16%) and BMI 6th (8.82%). This differs from narrative passages that place age, glucose and BMI as the top three. The app displays the artifact's actual values and notes that impurity importance is descriptive, not causal.
- **Categorical levels.** The CSV and saved encoders contain `Female`/`Male` only and four work types (`Govt_job`, `Private`, `Self-employed`, `children`). They do not contain `Other` gender or `Never_worked`; the form reflects the levels the model was actually trained on.
- **Input caps.** Glucose is capped at 168.805 mg/dL and BMI at 41.1 before scoring (the study's outlier limits); the app tells the user when an entered value was capped. The form limits adult profiles to ages 18–82, glucose 55–300 and BMI 14–60.

## Run locally

Requires Python 3.12 (the version pinned in `.python-version`; newer Python versions may also work).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>.

For a production-style local run (gunicorn is used on Render; it does not run natively on Windows):

```bash
gunicorn app:app --bind 0.0.0.0:8000 --workers 1 --threads 4 --timeout 60
```

## Tests

```bash
pip install pytest
python -m pytest -q
```

The suite covers page rendering, security headers, form and JSON validation, input caps, example-profile consensus, saved-artifact metrics, feature-importance order and the 413/415 error paths.

## HTTP API

### `POST /api/predict`

Send JSON with all ten fields. Returns each model's flag and probability, the consensus summary, warnings for capped inputs and context rows. Invalid or missing fields return `400` with a `fields` map; a non-JSON request returns `415`.

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 68,
    "gender": "Male",
    "ever_married": "Yes",
    "work_type": "Govt_job",
    "Residence_type": "Urban",
    "smoking_status": "formerly smoked",
    "avg_glucose_level": 180,
    "bmi": 31.5,
    "hypertension": "Yes",
    "heart_disease": "Yes"
  }'
```

Abbreviated response:

```json
{
  "ok": true,
  "research_only": true,
  "consensus": {
    "count": 2,
    "total": 3,
    "tone": "watch",
    "headline": "Two of three models flagged this profile"
  },
  "primary_model": "Random Forest",
  "primary_probability": 0.263,
  "models": [
    {"name": "Random Forest", "short": "RF", "flagged": false, "probability": 0.263},
    {"name": "Logistic Regression", "short": "LR", "flagged": true, "probability": 0.832},
    {"name": "SVM", "short": "SVM", "flagged": true, "probability": 0.602}
  ]
}
```

Allowed categorical values are the encoded study levels: `gender` `Female`/`Male`; `ever_married` `No`/`Yes`; `work_type` `Govt_job`/`Private`/`Self-employed`/`children`; `Residence_type` `Rural`/`Urban`; `smoking_status` `never smoked`/`formerly smoked`/`smokes`/`Unknown`. Binary fields accept `Yes`/`No`, true/false or 1/0.

### Other endpoints

- `GET /api/model-info` — dataset summary, metrics, chart series, feature importance and disclaimer.
- `GET /healthz` — lightweight readiness check (`{"status":"ok","models":3,"dataset":4981}`).

## Deploy on Render

The included `Procfile` runs one worker with four threads so the three models are loaded once per instance:

```text
web: gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 60
```

If configuring the service manually in Render:

| Setting | Value |
| --- | --- |
| Language / runtime | Python (`.python-version` pins 3.12) |
| Build command | `pip install -r requirements.txt` |
| Start command | `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 60` |
| Health check path | `/healthz` |

Live service (`stroke-app`, auto-deployed from `main`): <https://stroke-app-ov0i.onrender.com>

The older `https://stroke-risk-app.onrender.com` address belongs to a separate legacy Render service and does not serve this codebase.

## Project structure

```text
app.py                  Flask routes, page assembly, security headers
model_service.py        artifact loading, validation, prediction, evaluation
train.py                original training script (not run at app start-up)
model.joblib            saved models, scaler, encoders, caps, columns
brain_stroke_dataset.csv  4,981-record Kaggle stroke dataset
templates/index.html    single-page report and assessment UI
static/styles.css       visual system, responsive layout, print report CSS
static/app.js           sliders, reference rails, mobile menu, scroll state, chart, saved checks
static/ravi-dhiman.jpg  public GitHub avatar used in the researcher profile
static/favicon.svg      favicon
tests/test_app.py       pytest regression suite
Procfile                Render start command
```

## Privacy and security

- Assessment inputs are processed in memory for the response and are not written to a database, file or log by the app.
- Saved checks are opt-in and live only in the current browser under `stroke-risk-lab:checks:v1`; **Clear all** removes them. They are not sent to the server.
- Responses send a restrictive Content-Security-Policy, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, a referrer policy and `Cache-Control: no-store` on non-static responses. Requests are capped at 32 KB.
- Google Fonts (Bricolage Grotesque and Instrument Sans) are loaded from Google's font CDN; the page falls back to system fonts if they are unavailable.

## Researcher links

- Paper: <https://csjournals.com/IJCSC/PDF%2017-2/37.%20Ravi.pdf>
- GitHub: <https://github.com/raviidhiman>
- LinkedIn: <https://www.linkedin.com/in/raviidhiman>
- Portfolio: <https://raviidhiman.onrender.com>
- Email: <ravidhiman8673@gmail.com>

The LinkedIn URL comes from Ravi's public profile listing; confirm it and the contact email with Ravi before wider promotion.

## Citation

Ravi, Verma, V., & Sonu. (2026). Comparative Analysis of Machine Learning Algorithms for Brain Stroke Risk Prediction. *International Journal of Computer Science & Communication, 17*(2), 388–401.
