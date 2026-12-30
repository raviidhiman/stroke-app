"""Stroke Risk Lab: a research-only Flask demo comparing three ML models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

from model_service import (
    BINARY_FIELDS,
    CHOICE_FIELDS,
    DISCLAIMER,
    MODEL_META,
    MODEL_ORDER,
    NUMERIC_FIELDS,
    StrokeRiskService,
    ValidationError,
)

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__)
app.config.update(
    MAX_CONTENT_LENGTH=32 * 1024,
    JSON_SORT_KEYS=False,
)
app.json.ensure_ascii = False
service = StrokeRiskService(BASE_DIR)

CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src https://fonts.gstatic.com data:; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)

EXAMPLES = [
    {
        "id": "A",
        "label": "Profile A · 34F",
        "age": "34",
        "gender": "Female",
        "ever_married": "Yes",
        "work_type": "Private",
        "Residence_type": "Urban",
        "smoking_status": "never smoked",
        "avg_glucose_level": "86",
        "bmi": "22.4",
        "hypertension": "No",
        "heart_disease": "No",
    },
    {
        "id": "B",
        "label": "Profile B · 58F",
        "age": "58",
        "gender": "Female",
        "ever_married": "Yes",
        "work_type": "Self-employed",
        "Residence_type": "Urban",
        "smoking_status": "never smoked",
        "avg_glucose_level": "152",
        "bmi": "33",
        "hypertension": "Yes",
        "heart_disease": "No",
    },
    {
        "id": "C",
        "label": "Profile C · 68M",
        "age": "68",
        "gender": "Male",
        "ever_married": "Yes",
        "work_type": "Govt_job",
        "Residence_type": "Urban",
        "smoking_status": "formerly smoked",
        "avg_glucose_level": "180",
        "bmi": "31.5",
        "hypertension": "Yes",
        "heart_disease": "Yes",
    },
]


def _model_entry(name: str, badge: str | None = None) -> dict[str, Any]:
    metrics = service.metrics[name]["metrics"]
    confusion = service.metrics[name]["confusion"]
    return {
        "name": name,
        "short": MODEL_META[name]["short"],
        "kind": MODEL_META[name]["kind"],
        "tagline": MODEL_META[name]["tagline"],
        "badge": badge,
        "accent": MODEL_META[name]["accent"],
        "metrics": metrics,
        "confusion": confusion,
        "caught": confusion["tp"],
        "stroke_total": confusion["tp"] + confusion["fn"],
        "false_alarms": confusion["fp"],
        "non_stroke_total": confusion["tn"] + confusion["fp"],
    }


def build_page_data() -> dict[str, Any]:
    model_facts = [
        _model_entry("Random Forest", "Highest accuracy"),
        _model_entry("Logistic Regression", "Best ROC-AUC"),
        _model_entry("SVM", "Kernel baseline"),
    ]

    def percentages(metric: str) -> list[float]:
        return [
            round(service.metrics[name]["metrics"][metric] * 100.0, 2)
            for name in MODEL_ORDER
        ]

    def display_labels(metric: str, kind: str = "percent") -> list[str]:
        values = [service.metrics[name]["metrics"][metric] for name in MODEL_ORDER]
        if kind == "auc":
            return [f"{value:.4f}" for value in values]
        return [f"{value * 100.0:.2f}%" for value in values]

    chart_metrics = [
        {
            "key": "accuracy",
            "label": "Test accuracy",
            "values": percentages("accuracy"),
            "labels": display_labels("accuracy"),
            "kind": "percent",
            "note": (
                "Share of all 997 test records classified correctly. A high score "
                "can still hide missed strokes."
            ),
        },
        {
            "key": "stroke_recall",
            "label": "Stroke recall",
            "values": percentages("stroke_recall"),
            "labels": display_labels("stroke_recall"),
            "kind": "percent",
            "note": (
                "Share of the 50 true stroke cases the model flagged. Higher is "
                "better when missed cases are costly."
            ),
        },
        {
            "key": "stroke_precision",
            "label": "Stroke precision",
            "values": percentages("stroke_precision"),
            "labels": display_labels("stroke_precision"),
            "kind": "percent",
            "note": (
                "Share of flagged records that were true stroke cases. Low "
                "precision means more false alarms."
            ),
        },
        {
            "key": "stroke_f1",
            "label": "Stroke-class F1",
            "values": percentages("stroke_f1"),
            "labels": display_labels("stroke_f1"),
            "kind": "percent",
            "note": (
                "Harmonic mean of stroke-class precision and recall. It gives no "
                "credit for correctly clearing non-stroke records."
            ),
        },
        {
            "key": "weighted_f1",
            "label": "Weighted F1",
            "values": percentages("weighted_f1"),
            "labels": display_labels("weighted_f1"),
            "kind": "percent",
            "note": (
                "F1 averaged across both classes, weighted by their share of the "
                "test set. It is dominated by the 947 non-stroke records."
            ),
        },
        {
            "key": "roc_auc",
            "label": "ROC-AUC",
            "values": percentages("roc_auc"),
            "labels": display_labels("roc_auc", "auc"),
            "kind": "auc",
            "note": (
                "Probability that a random stroke case is ranked above a random "
                "non-stroke case. 0.50 is chance; 1.00 is perfect."
            ),
        },
    ]

    best_accuracy = max(
        (item["metrics"]["accuracy"], item["short"]) for item in model_facts
    )
    best_recall = max(
        (item["metrics"]["stroke_recall"], item["short"]) for item in model_facts
    )

    return {
        "meta": service.dataset,
        "models": model_facts,
        "order": MODEL_ORDER,
        "chart_metrics": chart_metrics,
        "importance": [
            {
                "key": item["key"],
                "label": item["label"],
                "value": item["value"],
                "percent": round(item["value"] * 100.0, 1),
            }
            for item in service.importance
        ],
        "best_accuracy": {
            "percent": round(best_accuracy[0] * 100.0, 2),
            "short": best_accuracy[1],
            "name": next(
                item["name"] for item in model_facts if item["short"] == best_accuracy[1]
            ),
        },
        "best_recall": {
            "percent": round(best_recall[0] * 100.0, 2),
            "short": best_recall[1],
            "name": next(
                item["name"] for item in model_facts if item["short"] == best_recall[1]
            ),
        },
        "examples": EXAMPLES,
        "field_labels": service.field_labels,
        "disclaimer": DISCLAIMER,
        "circles": {
            "radius": 76,
            "circumference": round(2 * 3.141592653589793 * 76, 2),
        },
        "best": {
            key: max(
                (item["metrics"][key] for item in model_facts),
            )
            for key in (
                "accuracy",
                "stroke_recall",
                "stroke_precision",
                "stroke_f1",
                "weighted_f1",
                "roc_auc",
            )
        },
    }


PAGE_DATA = build_page_data()

PAPER_URL = "https://csjournals.com/IJCSC/PDF%2017-2/37.%20Ravi.pdf"
PAPER_CITATION = (
    "Ravi, Verma, V., & Sonu. (2026). Comparative Analysis of Machine Learning "
    "Algorithms for Brain Stroke Risk Prediction. International Journal of "
    "Computer Science & Communication, 17(2), 388\u2013401."
)
PAPER = {
    "title": "Comparative Analysis of Machine Learning Algorithms for Brain Stroke Risk Prediction",
    "journal": "International Journal of Computer Science & Communication",
    "volume": "17",
    "issue": "2",
    "pages": "388\u2013401",
    "year": "2026",
    "url": PAPER_URL,
    "citation": PAPER_CITATION,
}
RESEARCHER = {
    "name": "Ravi Dhiman",
    "role": "AI/ML & full-stack developer",
    "programme": "MCA (Artificial Intelligence & Machine Learning)",
    "roll_no": "245101",
    "university": "Chaudhary Ranbir Singh University, Jind, Haryana",
    "supervisors": "Dr. Vishal Verma and Mr. Sonu",
    "email": "ravidhiman8673@gmail.com",
    "github": "https://github.com/raviidhiman",
    "linkedin": "https://www.linkedin.com/in/raviidhiman",
    "portfolio": "https://raviidhiman.onrender.com",
    "avatar": "ravi-dhiman.jpg",
}
PAGE_DATA.update(paper=PAPER, researcher=RESEARCHER)


def _render_page(
    *,
    form: dict[str, str] | None = None,
    assessment: dict[str, Any] | None = None,
    errors: dict[str, str] | None = None,
    status: int = 200,
):
    form = form if form is not None else service.default_form()
    errors = errors or {}
    scroll_target = "results" if assessment else ("assessment" if errors else "")
    client_payload = {
        "examples": EXAMPLES,
        "metrics": PAGE_DATA["chart_metrics"],
        "modelOrder": MODEL_ORDER,
        "models": {
            item["name"]: {
                "short": item["short"],
                "accent": item["accent"],
            }
            for item in PAGE_DATA["models"]
        },
    }
    if assessment is not None:
        client_payload["result"] = {
            "consensus": assessment["consensus"],
            "primary": {
                "name": assessment["primary"]["name"],
                "percent": round(assessment["primary"]["percent"], 1),
                "flagged": assessment["primary"]["flagged"],
            },
            "models": [
                {
                    "name": item["name"],
                    "short": item["short"],
                    "flagged": item["flagged"],
                    "percent": round(item["percent"], 1),
                }
                for item in assessment["models"]
            ],
            "input": assessment["input"],
        }
    return (
        render_template(
            "index.html",
            page=PAGE_DATA,
            form=form,
            assessment=assessment,
            errors=errors,
            scroll_target=scroll_target,
            circle=PAGE_DATA["circles"],
            numeric_fields=NUMERIC_FIELDS,
            choice_fields=CHOICE_FIELDS,
            binary_fields=BINARY_FIELDS,
            client_payload=client_payload,
        ),
        status,
    )


@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = CSP
    if not request.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
def home():
    return _render_page()


@app.post("/")
def assess():
    raw = {key: request.form.get(key, "") for key in service.field_labels}
    try:
        assessment = service.assess(raw)
    except ValidationError as exc:
        return _render_page(form=raw, errors=exc.errors, status=400)
    return _render_page(form=raw, assessment=assessment)


@app.post("/api/predict")
def api_predict():
    if not request.is_json:
        return (
            jsonify(
                ok=False,
                error="Send a JSON object with Content-Type: application/json.",
            ),
            415,
        )
    raw = request.get_json(silent=True)
    if not isinstance(raw, dict):
        return jsonify(ok=False, error="Request body must be a JSON object."), 400
    try:
        assessment = service.assess(raw)
    except ValidationError as exc:
        return (
            jsonify(
                ok=False,
                error="Please check the highlighted fields.",
                fields=exc.errors,
            ),
            400,
        )
    return jsonify(service.api_payload(assessment))


@app.get("/api/model-info")
def api_model_info():
    return jsonify(
        ok=True,
        research_only=True,
        disclaimer=DISCLAIMER,
        dataset=service.dataset,
        paper=PAGE_DATA["paper"],
        researcher=PAGE_DATA["researcher"],
        models=PAGE_DATA["models"],
        chart_metrics=PAGE_DATA["chart_metrics"],
        feature_importance=[
            {"feature": item["key"], "label": item["label"], "weight": round(item["value"], 6)}
            for item in service.importance
        ],
        threshold=0.5,
    )


@app.get("/healthz")
def healthz():
    return jsonify(status="ok", models=len(service.models), dataset=service.dataset["records"])


@app.errorhandler(413)
def too_large(_error):
    if request.path.startswith("/api/"):
        return jsonify(ok=False, error="Request body is too large."), 413
    return _render_page(
        errors={"_form": "That request was too large. Please try again."}, status=413
    )


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
