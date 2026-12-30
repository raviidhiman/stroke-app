"""Regression tests for the Stroke Risk Lab web app and research metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app as stroke_app  # noqa: E402
from model_service import NUMERIC_FIELDS, ValidationError  # noqa: E402


PROFILE_A = {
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
}

PROFILE_B = {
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
}

PROFILE_C = {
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
}


@pytest.fixture()
def client():
    stroke_app.app.config.update(TESTING=True)
    return stroke_app.app.test_client()


@pytest.fixture(scope="module")
def service():
    return stroke_app.service


# --------------------------------------------------------------------- pages


def test_home_page_renders_research_demo(client):
    response = client.get("/")
    assert response.status_code == 200
    html = response.get_data(as_text=True)

    assert "Stroke Risk Lab" in html
    assert "Stroke emergency" in html
    assert "Research demo only" not in html  # disclaimer appears with a result
    assert "made legible" in html
    assert "Ten details. Three independent reads." in html
    assert 'id="risk-form"' in html
    assert 'id="results"' not in html
    assert "no-js" in html
    assert "/static/app.js" in html
    assert "/static/styles.css" in html


def test_home_surfaces_paper_researcher_and_contact_links(client):
    response = client.get("/")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    paper_url = "https://csjournals.com/IJCSC/PDF%2017-2/37.%20Ravi.pdf"

    assert html.count(paper_url) >= 5
    assert 'class="nav-paper"' in html
    assert 'class="hero-paper"' in html
    assert "Read the research paper (PDF)" in html
    assert "Comparative Analysis of Machine Learning Algorithms for Brain Stroke Risk Prediction" in html
    assert "Published in IJCSC" in html

    assert "Ravi Dhiman" in html
    assert "AI/ML &amp; full-stack developer" in html
    assert "Chaudhary Ranbir Singh University, Jind, Haryana" in html
    assert "Dr. Vishal Verma and Mr. Sonu" in html
    assert "245101" in html
    assert 'src="/static/ravi-dhiman.jpg"' in html
    assert 'alt="Portrait of Ravi Dhiman"' in html

    for url in (
        "https://github.com/raviidhiman",
        "https://www.linkedin.com/in/raviidhiman",
        "https://raviidhiman.onrender.com",
    ):
        assert f'href="{url}"' in html
    assert 'href="mailto:ravidhiman8673@gmail.com"' in html
    assert 'id="contact"' in html
    assert 'target="_blank" rel="noopener noreferrer"' in html

    avatar = client.get("/static/ravi-dhiman.jpg")
    assert avatar.status_code == 200
    assert avatar.mimetype == "image/jpeg"
    assert len(avatar.data) > 10_000


def test_results_graph_appears_before_assessment_on_landing(client):
    html = client.get("/").get_data(as_text=True)
    assert html.index('id="models"') < html.index('id="assessment"')
    assert html.index('id="assessment"') < html.index('id="research"') < html.index('id="about"')
    assert "View results graph" in html
    assert 'href="#models"' in html
    assert "Three algorithms, read side by side." in html


def test_reference_ranges_are_shown_as_context_not_diagnosis(client):
    html = client.get("/").get_data(as_text=True)
    assert "Common fasting range: 70–99 mg/dL" in html
    assert "Healthy adult range: 18.5–24.9" in html
    assert "Study adults: 18–82" in html
    assert "Usual normal BP: under 120/80 mm Hg" in html
    assert "No diagnosed heart condition = No" in html
    assert "Common ranges are context only." in html
    assert "do not change how the models score the ten study fields" in html
    assert 'class="ref-rail js-only" data-ref-for="avg_glucose_level"' in html
    assert 'data-ref-low="70" data-ref-high="99"' in html
    assert 'data-ref-for="bmi"' in html
    assert 'data-ref-low="18.5" data-ref-high="24.9"' in html
    assert 'data-ref-for="age"' not in html  # age has a study range, no healthy band
    assert "under 18.5 is underweight" in html


def test_reference_metadata_does_not_change_model_context_or_inputs(client):
    by_key = {field["key"]: field for field in NUMERIC_FIELDS}
    glucose = by_key["avg_glucose_level"]["reference"]
    bmi = by_key["bmi"]["reference"]
    age = by_key["age"]["reference"]
    assert (glucose["band_low"], glucose["band_high"], glucose["kind"]) == (70, 99, "glucose")
    assert (bmi["band_low"], bmi["band_high"], bmi["kind"]) == (18.5, 24.9, "bmi")
    assert "band_low" not in age and age["badge"] == "Study adults: 18–82"

    # Range guidance is contextual only: the model still sees the original values.
    response = client.post("/api/predict", json=PROFILE_A)
    data = response.get_json()
    assert response.status_code == 200
    assert data["input"]["avg_glucose_level"] == 86.0
    assert data["input"]["bmi"] == 22.4
    context = {row["label"]: row for row in data["context"]}
    assert "70–99" in context["Average glucose"]["reference"]
    assert "18.5–24.9" in context["BMI"]["reference"]
    assert "18–82" in context["Age"]["reference"]
    assert all(row.get("reference") for row in data["context"])

    # Out-of-reference values are still scored and never rejected for that reason.
    payload = dict(PROFILE_B)
    payload["avg_glucose_level"] = "60"
    payload["bmi"] = "45"
    out_of_range = client.post("/api/predict", json=payload)
    assert out_of_range.status_code == 200
    assert out_of_range.get_json()["input"]["avg_glucose_level"] == 60.0


def test_home_security_headers(client):
    response = client.get("/")
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
    assert "script-src 'self'" in response.headers["Content-Security-Policy"]
    assert "no-store" in response.headers["Cache-Control"]


def test_static_assets_are_served(client):
    for path in (
        "/static/styles.css",
        "/static/app.js",
        "/static/favicon.svg",
    ):
        response = client.get(path)
        assert response.status_code == 200, path
        assert response.data


def test_healthz(client):
    response = client.get("/healthz")
    assert response.status_code == 200
    data = response.get_json()
    assert data == {"status": "ok", "models": 3, "dataset": 4981}


def test_model_info_api(client):
    response = client.get("/api/model-info")
    assert response.status_code == 200
    data = response.get_json()
    assert data["ok"] is True
    assert data["research_only"] is True
    assert data["threshold"] == 0.5
    assert data["dataset"]["records"] == 4981
    assert len(data["models"]) == 3
    assert data["chart_metrics"][0]["key"] == "accuracy"


# --------------------------------------------------------------- form flow


def test_form_assessment_returns_results_for_profile_b(client):
    response = client.post("/", data=PROFILE_B)
    assert response.status_code == 200
    html = response.get_data(as_text=True)

    assert 'id="results"' in html
    assert "All three models flagged this profile" in html
    assert "Research demo only" in html
    assert "Print / save PDF" in html
    assert "60.0" in html or "69.2" in html or "85.0" in html
    assert 'id="save-check"' in html
    assert "Your profile in context" in html


def test_form_assessment_shows_model_disagreement_for_profile_c(client):
    response = client.post("/", data=PROFILE_C)
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "Two of three models flagged this profile" in html
    assert "SVM" in html
    assert "class call comes from the SVM decision boundary" in html


def test_form_assessment_none_flagged_for_profile_a(client):
    response = client.post("/", data=PROFILE_A)
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "No model flagged this profile" in html


def test_form_validation_errors_render_with_accessible_summary(client):
    invalid = dict(PROFILE_A)
    invalid["age"] = "9"
    del invalid["gender"]
    invalid["smoking_status"] = "sometimes"
    response = client.post("/", data=invalid)
    assert response.status_code == 400
    html = response.get_data(as_text=True)

    assert 'id="error-summary"' in html
    assert "We couldn't run the models yet." in html
    assert 'id="results"' not in html
    assert "Age: Enter a value between 18 and 82 years." in html
    assert "Sex recorded: Select sex recorded." in html
    assert "Choose one of:" in html
    assert 'aria-invalid="true"' in html
    assert 'id="field-age"' in html
    assert "field--error" in html


def test_form_error_keeps_other_values(client):
    invalid = dict(PROFILE_A)
    invalid["bmi"] = "not-a-number"
    response = client.post("/", data=invalid)
    assert response.status_code == 400
    html = response.get_data(as_text=True)
    assert 'value="not-a-number"' in html
    assert 'value="34"' in html
    assert "Enter body mass index (bmi) as a number." in html


def test_validation_accepts_whitespace_and_case_variants(client):
    payload = dict(PROFILE_A)
    payload["gender"] = " female "
    payload["work_type"] = "private"
    payload["smoking_status"] = "NEVER SMOKED"
    payload["hypertension"] = "yes"
    payload["heart_disease"] = "true"
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    data = response.get_json()
    assert data["input"]["gender"] == "Female"
    assert data["input"]["work_type"] == "Private"
    assert data["input"]["hypertension"] == "Yes"
    assert data["input"]["heart_disease"] == "Yes"


# ---------------------------------------------------------------- API flow


def test_api_predict_success_profile_b(client):
    response = client.post("/api/predict", json=PROFILE_B)
    assert response.status_code == 200
    data = response.get_json()

    assert data["ok"] is True
    assert data["research_only"] is True
    assert "not a medical diagnosis" in data["disclaimer"]
    assert data["threshold"] == 0.5
    assert data["primary_model"] == "Random Forest"
    assert data["primary_probability"] == pytest.approx(0.663, abs=0.002)
    assert data["consensus"]["count"] == 3
    assert data["consensus"]["tone"] == "alert"
    assert [model["name"] for model in data["models"]] == [
        "Random Forest",
        "Logistic Regression",
        "SVM",
    ]
    assert all(model["flagged"] is True for model in data["models"])
    assert all(0.0 <= model["probability"] <= 1.0 for model in data["models"])
    assert data["warnings"] == []


def test_api_predict_profile_c_disagreement(client):
    response = client.post("/api/predict", json=PROFILE_C)
    assert response.status_code == 200
    data = response.get_json()
    by_name = {model["name"]: model for model in data["models"]}

    assert by_name["Random Forest"]["flagged"] is False
    assert by_name["Logistic Regression"]["flagged"] is True
    assert by_name["SVM"]["flagged"] is True
    assert data["consensus"]["count"] == 2
    assert data["consensus"]["tone"] == "watch"


def test_api_predict_profile_a_all_clear(client):
    response = client.post("/api/predict", json=PROFILE_A)
    assert response.status_code == 200
    data = response.get_json()
    assert data["consensus"]["count"] == 0
    assert data["consensus"]["tone"] == "calm"
    assert all(model["flagged"] is False for model in data["models"])


def test_api_predict_caps_extreme_values_and_warns(client):
    payload = dict(PROFILE_B)
    payload["avg_glucose_level"] = 300
    payload["bmi"] = 60
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    data = response.get_json()

    assert data["scored_values"]["avg_glucose_level"] == pytest.approx(168.805, abs=1e-6)
    assert data["scored_values"]["bmi"] == pytest.approx(41.1, abs=1e-6)
    assert data["input"]["avg_glucose_level"] == 300.0
    assert data["input"]["bmi"] == 60.0
    assert len(data["warnings"]) == 2
    assert any("168.805" in warning for warning in data["warnings"])
    assert any("41.1" in warning for warning in data["warnings"])


def test_api_predict_validation_errors(client):
    payload = dict(PROFILE_A)
    payload["age"] = 7
    payload["avg_glucose_level"] = ""
    payload["bmi"] = "NaN"
    del payload["heart_disease"]
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 400
    data = response.get_json()
    assert data["ok"] is False
    assert set(data["fields"]) == {"age", "avg_glucose_level", "bmi", "heart_disease"}


def test_api_rejects_non_json_and_non_object(client):
    response = client.post("/api/predict", data="age=34")
    assert response.status_code == 415
    assert response.get_json()["ok"] is False

    response = client.post("/api/predict", json=["not", "an", "object"])
    assert response.status_code == 400
    assert response.get_json()["ok"] is False

    response = client.post("/api/predict", data="{bad json", content_type="application/json")
    assert response.status_code == 400
    assert response.get_json()["ok"] is False


def test_oversized_request_is_rejected(client):
    response = client.post(
        "/api/predict",
        data="x" * (40 * 1024),
        content_type="application/json",
    )
    assert response.status_code == 413
    assert response.get_json()["ok"] is False

    response = client.post("/", data={"age": "x" * (40 * 1024)})
    assert response.status_code == 413
    html = response.get_data(as_text=True)
    assert "That request was too large" in html


# ------------------------------------------------------------- validation


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("age", "17.9"),
        ("age", "82.1"),
        ("age", "abc"),
        ("age", "nan"),
        ("age", "inf"),
        ("age", True),
        ("age", None),
        ("avg_glucose_level", "54.9"),
        ("avg_glucose_level", "301"),
        ("bmi", "13.9"),
        ("bmi", "60.1"),
        ("gender", "Other"),
        ("work_type", "Never_worked"),
        ("Residence_type", ""),
        ("smoking_status", "unknown status"),
        ("hypertension", "maybe"),
        ("heart_disease", 2),
    ],
)
def test_normalise_rejects_invalid_values(service, field, value):
    payload = dict(PROFILE_A)
    payload[field] = value
    with pytest.raises(ValidationError) as excinfo:
        service.normalise(payload)
    assert field in excinfo.value.errors


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("age", "18", 18.0),
        ("age", 82, 82.0),
        ("avg_glucose_level", "55", 55.0),
        ("avg_glucose_level", "300.0", 300.0),
        ("bmi", "14", 14.0),
        ("bmi", 60, 60.0),
        ("hypertension", True, "Yes"),
        ("hypertension", False, "No"),
        ("hypertension", 1, "Yes"),
        ("heart_disease", "n", "No"),
        ("heart_disease", "Y", "Yes"),
    ],
)
def test_normalise_accepts_boundaries_and_boolean_aliases(service, field, value, expected):
    payload = dict(PROFILE_A)
    payload[field] = value
    clean = service.normalise(payload)
    assert clean[field] == expected


# -------------------------------------------------- metrics and research facts


def test_dataset_summary_matches_source_csv(service):
    meta = service.dataset
    assert meta["records"] == 4981
    assert meta["features"] == 10
    assert meta["stroke_cases"] == 248
    assert meta["no_stroke"] == 4733
    assert meta["prevalence"] == pytest.approx(248 / 4981)
    assert meta["test"] == {"total": 997, "stroke": 50, "no_stroke": 947}
    assert meta["train"] == {"total": 3984, "stroke": 198, "no_stroke": 3786}
    assert meta["smote_train"] == {"total": 7572, "stroke": 3786, "no_stroke": 3786}


def test_holdout_metrics_match_saved_models(service):
    expected = {
        "Random Forest": {
            "accuracy": 0.8706,
            "stroke_precision": 0.1681,
            "stroke_recall": 0.40,
            "stroke_f1": 0.2367,
            "weighted_f1": 0.8946,
            "roc_auc": 0.8183,
            "confusion": {"tn": 848, "fp": 99, "fn": 30, "tp": 20},
        },
        "Logistic Regression": {
            "accuracy": 0.7482,
            "stroke_precision": 0.1423,
            "stroke_recall": 0.80,
            "stroke_f1": 0.2417,
            "weighted_f1": 0.8186,
            "roc_auc": 0.8435,
            "confusion": {"tn": 706, "fp": 241, "fn": 10, "tp": 40},
        },
        "SVM": {
            "accuracy": 0.7844,
            "stroke_precision": 0.1233,
            "stroke_recall": 0.54,
            "stroke_f1": 0.2007,
            "weighted_f1": 0.8415,
            "roc_auc": 0.7656,
            "confusion": {"tn": 755, "fp": 192, "fn": 23, "tp": 27},
        },
    }

    for name, wanted in expected.items():
        result = service.metrics[name]
        for metric in (
            "accuracy",
            "stroke_precision",
            "stroke_recall",
            "stroke_f1",
            "weighted_f1",
            "roc_auc",
        ):
            assert result["metrics"][metric] == pytest.approx(wanted[metric], abs=0.0001), (
                name,
                metric,
            )
        assert result["confusion"] == wanted["confusion"], name
        assert sum(result["confusion"].values()) == 997


def test_confusion_counts_and_reported_metrics_are_consistent(service):
    for name, result in service.metrics.items():
        metrics = result["metrics"]
        c = result["confusion"]
        assert c["tp"] + c["fn"] == 50
        assert c["tn"] + c["fp"] == 947
        assert metrics["stroke_recall"] == pytest.approx(c["tp"] / (c["tp"] + c["fn"]))
        assert metrics["stroke_precision"] == pytest.approx(c["tp"] / (c["tp"] + c["fp"]))
        assert metrics["accuracy"] == pytest.approx((c["tp"] + c["tn"]) / 997)
        precision, recall = metrics["stroke_precision"], metrics["stroke_recall"]
        assert metrics["stroke_f1"] == pytest.approx(
            2 * precision * recall / (precision + recall)
        )
        # Weighted F1 is dominated by the 947-record non-stroke class.
        assert metrics["weighted_f1"] > metrics["stroke_f1"] + 0.5, name


def test_feature_importance_is_actual_random_forest_artifact(service):
    importance = service.importance
    assert [item["key"] for item in importance[:3]] == [
        "age",
        "smoking_status",
        "work_type",
    ]
    assert sum(item["value"] for item in importance) == pytest.approx(1.0, abs=1e-9)
    assert importance[0]["value"] == pytest.approx(0.4026, abs=0.001)
    keys = [item["key"] for item in importance]
    assert keys.index("avg_glucose_level") > keys.index("work_type")
    assert keys.index("bmi") > keys.index("avg_glucose_level")


def test_page_data_best_values(service):
    page = stroke_app.PAGE_DATA
    assert page["best_accuracy"] == {"percent": 87.06, "short": "RF", "name": "Random Forest"}
    assert page["best_recall"] == {"percent": 80.0, "short": "LR", "name": "Logistic Regression"}

    chart = {item["key"]: item for item in page["chart_metrics"]}
    assert chart["accuracy"]["values"] == [87.06, 74.82, 78.44]
    assert chart["accuracy"]["labels"] == ["87.06%", "74.82%", "78.44%"]
    assert chart["stroke_recall"]["values"] == [40.0, 80.0, 54.0]
    assert chart["roc_auc"]["values"] == [81.83, 84.35, 76.56]
    assert chart["roc_auc"]["labels"] == ["0.8183", "0.8435", "0.7656"]


def test_html_surfaces_stroke_class_recall_not_only_accuracy(client):
    response = client.get("/")
    html = response.get_data(as_text=True)
    assert "40.00%" in html
    assert "80.00%" in html
    assert "54.00%" in html
    assert "misses 30 of 50 stroke cases" in html
    assert "raises 241 false alarms" in html
    # The saved RF ranks smoking status above glucose and BMI.
    assert "age carries the most weight, followed by smoking status and work type" in html
