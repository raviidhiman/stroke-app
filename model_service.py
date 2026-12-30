"""Model loading, input validation, prediction and transparent evaluation.

The saved artifacts in ``model.joblib`` are the source of truth for scoring.
Held-out metrics are recomputed from the original CSV with the same split and
preprocessing used in ``train.py`` so the web app can show the full picture
(including stroke-class recall and false alarms), not just accuracy.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

DISCLAIMER = (
    "Research demo only. This is not a medical diagnosis or a clinical risk score. "
    "A not-flagged result does not rule out a stroke. For sudden face drooping, arm "
    "weakness or trouble speaking, call your local emergency number immediately."
)

MODEL_ORDER = ["Random Forest", "Logistic Regression", "SVM"]

MODEL_META: dict[str, dict[str, str]] = {
    "Random Forest": {
        "short": "RF",
        "kind": "Tree ensemble",
        "tagline": "100 decision trees, max depth 11",
        "description": (
            "Averages 100 decision trees to capture non-linear combinations of "
            "risk factors. It has the highest overall accuracy in testing."
        ),
        "accent": "teal",
    },
    "Logistic Regression": {
        "short": "LR",
        "kind": "Linear baseline",
        "tagline": "L2-regularised linear model",
        "description": (
            "Models stroke probability as a weighted sum of the inputs. It is "
            "simple and transparent, with the best ROC-AUC in testing."
        ),
        "accent": "coral",
    },
    "SVM": {
        "short": "SVM",
        "kind": "Kernel boundary",
        "tagline": "RBF-kernel support vector machine",
        "description": (
            "Finds a non-linear boundary between classes. Its class call uses "
            "the SVM decision boundary, which can differ from its probability."
        ),
        "accent": "blue",
    },
}

NUMERIC_FIELDS: list[dict[str, Any]] = [
    {
        "key": "age",
        "label": "Age",
        "group": "about",
        "unit": "years",
        "min": 18,
        "max": 82,
        "step": 1,
        "default": 50,
        "decimals": 0,
        "help": "This demo is limited to adult profiles aged 18 to 82.",
        "reference": {
            "badge": "Study adults: 18\u201382",
            "kind": "age",
        },
    },
    {
        "key": "avg_glucose_level",
        "label": "Average blood glucose",
        "group": "clinical",
        "unit": "mg/dL",
        "min": 55,
        "max": 300,
        "step": 0.1,
        "default": 95,
        "decimals": 1,
        "help": (
            "Use the average from a recent blood test. Common adult fasting "
            "reference: 70\u201399 mg/dL; 100\u2013125 mg/dL is often classified as "
            "prediabetes and 126 mg/dL or higher as diabetes on repeat testing. "
            "The model caps values above 168.8 mg/dL at the study limit."
        ),
        "reference": {
            "badge": "Common fasting range: 70\u201399 mg/dL",
            "kind": "glucose",
            "band_low": 70,
            "band_high": 99,
            "low_label": "Within range",
            "high_label": "Above range",
            "below_label": "Below range",
        },
    },
    {
        "key": "bmi",
        "label": "Body mass index (BMI)",
        "group": "clinical",
        "unit": "kg/m²",
        "min": 14,
        "max": 60,
        "step": 0.1,
        "default": 26,
        "decimals": 1,
        "help": (
            "Weight in kilograms divided by height in metres squared. Common "
            "WHO adult reference: under 18.5 is underweight, 18.5\u201324.9 is "
            "healthy, and 25.0 or above is overweight. Values above 41.1 are "
            "capped at the study limit before scoring."
        ),
        "reference": {
            "badge": "Healthy adult range: 18.5\u201324.9",
            "kind": "bmi",
            "band_low": 18.5,
            "band_high": 24.9,
            "low_label": "Within range",
            "high_label": "Above range",
            "below_label": "Below range",
        },
    },
]

CHOICE_FIELDS: list[dict[str, Any]] = [
    {
        "key": "gender",
        "label": "Sex recorded",
        "group": "about",
        "placeholder": "Select sex",
        "help": "The study dataset contains only Female and Male records.",
        "labels": {"Female": "Female", "Male": "Male"},
    },
    {
        "key": "ever_married",
        "label": "Ever married",
        "group": "about",
        "placeholder": "Select an option",
        "help": "Marital history as recorded in the dataset.",
        "labels": {"No": "No", "Yes": "Yes"},
    },
    {
        "key": "work_type",
        "label": "Work type",
        "group": "lifestyle",
        "placeholder": "Select work type",
        "help": "Choose the closest match. The dataset uses 'children' as its dependent category.",
        "labels": {
            "Govt_job": "Government job",
            "Private": "Private sector",
            "Self-employed": "Self-employed",
            "children": "Child / dependent",
        },
    },
    {
        "key": "Residence_type",
        "label": "Residence",
        "group": "lifestyle",
        "placeholder": "Select residence",
        "help": "Where the person lives.",
        "labels": {"Rural": "Rural", "Urban": "Urban"},
    },
    {
        "key": "smoking_status",
        "label": "Smoking status",
        "group": "lifestyle",
        "placeholder": "Select smoking status",
        "help": "'Not known' means the dataset has no smoking history for this record.",
        "labels": {
            "never smoked": "Never smoked",
            "formerly smoked": "Formerly smoked",
            "smokes": "Currently smokes",
            "Unknown": "Not known / not recorded",
        },
    },
]

BINARY_FIELDS: list[dict[str, Any]] = [
    {
        "key": "hypertension",
        "label": "High blood pressure",
        "help": "Diagnosed high blood pressure, or taking medication for it.",
        "reference": "Usual normal BP: under 120/80 mm Hg",
    },
    {
        "key": "heart_disease",
        "label": "Heart disease",
        "help": "Any diagnosed heart condition, including atrial fibrillation.",
        "reference": "No diagnosed heart condition = No",
    },
]

FEATURE_LABELS = {
    "age": "Age",
    "smoking_status": "Smoking status",
    "work_type": "Work type",
    "ever_married": "Ever married",
    "avg_glucose_level": "Average glucose",
    "bmi": "BMI",
    "hypertension": "High blood pressure",
    "gender": "Sex recorded",
    "Residence_type": "Residence",
    "heart_disease": "Heart disease",
}

BINARY_ACCEPT = {
    "yes": "Yes",
    "y": "Yes",
    "true": "Yes",
    "1": "Yes",
    "no": "No",
    "n": "No",
    "false": "No",
    "0": "No",
}


class ValidationError(ValueError):
    """Raised when one or more submitted fields are missing or invalid."""

    def __init__(self, errors: dict[str, str]):
        super().__init__("Please check the highlighted fields.")
        self.errors = errors


class StrokeRiskService:
    """Loads the trained artifacts once and serves predictions and facts."""

    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        artifact = joblib.load(self.base_dir / "model.joblib")
        self.models: dict[str, Any] = artifact["models"]
        self.scaler = artifact["scaler"]
        self.encoders = artifact["encoders"]
        self.caps = {key: float(value) for key, value in artifact["caps"].items()}
        self.columns = list(artifact["columns"])
        self.raw_df = pd.read_csv(self.base_dir / "brain_stroke_dataset.csv")

        if set(self.models) != set(MODEL_ORDER):
            raise RuntimeError("model.joblib does not contain the expected three models.")
        if self.columns != self.raw_df.drop(columns="stroke").columns.tolist():
            raise RuntimeError("The saved model columns do not match the dataset.")

        self.test_size, self.test_stroke_cases = self._test_set_size()
        self.test_non_stroke_cases = self.test_size - self.test_stroke_cases
        self.metrics = self._evaluate_models()
        self.importance = self._feature_importance()
        self.dataset = self._dataset_summary()
        self.field_labels = self._field_labels()

    # ------------------------------------------------------------------ facts
    def _preprocessed_frame(self) -> pd.DataFrame:
        df = self.raw_df.copy()
        for column, encoder in self.encoders.items():
            df[column] = encoder.transform(df[column])
        for column, cap in self.caps.items():
            df[column] = df[column].clip(upper=cap)
        return df

    def _split(self):
        df = self._preprocessed_frame()
        X, y = df.drop(columns="stroke"), df["stroke"]
        return train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

    def _test_set_size(self) -> tuple[int, int]:
        _, _, _, y_test = self._split()
        return int(len(y_test)), int(y_test.sum())

    def _evaluate_models(self) -> dict[str, dict[str, Any]]:
        _, X_test, _, y_test = self._split()
        scaled = self.scaler.transform(X_test)
        evaluation: dict[str, dict[str, Any]] = {}
        for name in MODEL_ORDER:
            model = self.models[name]
            pred = model.predict(scaled)
            prob = model.predict_proba(scaled)[:, 1]
            tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
            evaluation[name] = {
                "metrics": {
                    "accuracy": float(accuracy_score(y_test, pred)),
                    "stroke_precision": float(
                        precision_score(y_test, pred, zero_division=0)
                    ),
                    "stroke_recall": float(recall_score(y_test, pred, zero_division=0)),
                    "stroke_f1": float(f1_score(y_test, pred, zero_division=0)),
                    "weighted_precision": float(
                        precision_score(y_test, pred, average="weighted", zero_division=0)
                    ),
                    "weighted_recall": float(
                        recall_score(y_test, pred, average="weighted", zero_division=0)
                    ),
                    "weighted_f1": float(
                        f1_score(y_test, pred, average="weighted", zero_division=0)
                    ),
                    "roc_auc": float(roc_auc_score(y_test, prob)),
                },
                "confusion": {
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tp": int(tp),
                },
            }
        return evaluation

    def _feature_importance(self) -> list[dict[str, Any]]:
        forest = self.models["Random Forest"]
        pairs = [
            {
                "key": feature,
                "label": FEATURE_LABELS.get(feature, feature.replace("_", " ").title()),
                "value": float(value),
            }
            for feature, value in zip(self.columns, forest.feature_importances_)
        ]
        return sorted(pairs, key=lambda item: item["value"], reverse=True)

    def _dataset_summary(self) -> dict[str, Any]:
        df = self.raw_df
        total = int(len(df))
        strokes = int(df["stroke"].sum())
        non_strokes = total - strokes
        _, _, y_train, y_test = self._split()
        train_strokes = int(y_train.sum())
        train_non_strokes = int(len(y_train) - train_strokes)
        test_strokes = int(y_test.sum())
        test_non_strokes = int(len(y_test) - test_strokes)
        return {
            "records": total,
            "features": int(df.shape[1] - 1),
            "stroke_cases": strokes,
            "no_stroke": non_strokes,
            "prevalence": strokes / total,
            "train": {
                "total": int(len(y_train)),
                "stroke": train_strokes,
                "no_stroke": train_non_strokes,
            },
            "test": {
                "total": int(len(y_test)),
                "stroke": test_strokes,
                "no_stroke": test_non_strokes,
            },
            "smote_train": {
                "total": train_non_strokes * 2,
                "stroke": train_non_strokes,
                "no_stroke": train_non_strokes,
            },
            "medians": {
                "age": float(df["age"].median()),
                "avg_glucose_level": float(df["avg_glucose_level"].median()),
                "bmi": float(df["bmi"].median()),
            },
            "stroke_medians": {
                "age": float(df.loc[df["stroke"] == 1, "age"].median()),
                "avg_glucose_level": float(
                    df.loc[df["stroke"] == 1, "avg_glucose_level"].median()
                ),
                "bmi": float(df.loc[df["stroke"] == 1, "bmi"].median()),
            },
            "no_stroke_medians": {
                "age": float(df.loc[df["stroke"] == 0, "age"].median()),
                "avg_glucose_level": float(
                    df.loc[df["stroke"] == 0, "avg_glucose_level"].median()
                ),
                "bmi": float(df.loc[df["stroke"] == 0, "bmi"].median()),
            },
        }

    def _field_labels(self) -> dict[str, str]:
        labels = {field["key"]: field["label"] for field in NUMERIC_FIELDS}
        labels.update({field["key"]: field["label"] for field in CHOICE_FIELDS})
        labels.update({field["key"]: field["label"] for field in BINARY_FIELDS})
        return labels

    # --------------------------------------------------------------- validation
    def default_form(self) -> dict[str, str]:
        form = {field["key"]: "" for field in NUMERIC_FIELDS}
        form.update({field["key"]: "" for field in CHOICE_FIELDS})
        form.update({field["key"]: "" for field in BINARY_FIELDS})
        for field in NUMERIC_FIELDS:
            form[field["key"]] = str(field["default"])
        return form

    def field_inputs(self) -> list[dict[str, Any]]:
        """Return the browser-facing field definitions (used by JS helpers)."""
        return [
            {**field, "name": field["key"]} for field in NUMERIC_FIELDS
        ]

    def normalise(self, raw: dict[str, Any]) -> dict[str, Any]:
        errors: dict[str, str] = {}
        clean: dict[str, Any] = {}

        for field in NUMERIC_FIELDS:
            key, label = field["key"], field["label"]
            value = raw.get(key, "")
            if value is None or (isinstance(value, str) and not value.strip()):
                errors[key] = f"Enter {label.lower()}."
                continue
            if isinstance(value, bool):
                errors[key] = f"{label} must be a number."
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                errors[key] = f"Enter {label.lower()} as a number."
                continue
            if not math.isfinite(number):
                errors[key] = f"Enter a finite number for {label.lower()}."
                continue
            if number < field["min"] or number > field["max"]:
                errors[key] = (
                    f"Enter a value between {field['min']:g} and {field['max']:g} "
                    f"{field['unit']}."
                )
                continue
            clean[key] = number

        for field in CHOICE_FIELDS:
            key, label = field["key"], field["label"]
            value = raw.get(key, "")
            if not isinstance(value, str) or not value.strip():
                errors[key] = f"Select {label.lower()}."
                continue
            value = value.strip()
            options = list(self.encoders[key].classes_)
            match = next((opt for opt in options if opt.lower() == value.lower()), None)
            if match is None:
                allowed = ", ".join(field["labels"].get(opt, opt) for opt in options)
                errors[key] = f"Choose one of: {allowed}."
                continue
            clean[key] = match

        for field in BINARY_FIELDS:
            key, label = field["key"], field["label"]
            value = raw.get(key, None)
            if value is None or (isinstance(value, str) and not value.strip()):
                errors[key] = f"Choose Yes or No for {label.lower()}."
                continue
            if isinstance(value, bool):
                clean[key] = "Yes" if value else "No"
            elif isinstance(value, (int, float)) and value in (0, 1):
                clean[key] = "Yes" if int(value) == 1 else "No"
            elif isinstance(value, str) and value.strip().lower() in BINARY_ACCEPT:
                clean[key] = BINARY_ACCEPT[value.strip().lower()]
            else:
                errors[key] = f"Choose Yes or No for {label.lower()}."
                continue

        if errors:
            raise ValidationError(errors)
        return clean

    # --------------------------------------------------------------- prediction
    def assess(self, raw: dict[str, Any]) -> dict[str, Any]:
        clean = self.normalise(raw)
        row: dict[str, Any] = {}
        for key, encoder in self.encoders.items():
            row[key] = int(encoder.transform([clean[key]])[0])
        for key in ("hypertension", "heart_disease"):
            row[key] = 1 if clean[key] == "Yes" else 0

        warnings: list[str] = []
        scored_values = {}
        for key in ("age", "avg_glucose_level", "bmi"):
            cap = self.caps.get(key)
            scored = min(clean[key], cap) if cap is not None else clean[key]
            scored_values[key] = scored
            if cap is not None and clean[key] > cap:
                warnings.append(
                    f"{self.field_labels[key]} entered ({clean[key]:g}) is above the "
                    f"study limit; {cap:g} was used for scoring."
                )
            row[key] = scored

        frame = pd.DataFrame([row], columns=self.columns)
        scaled = self.scaler.transform(frame[self.columns])

        models: list[dict[str, Any]] = []
        for name in MODEL_ORDER:
            model = self.models[name]
            probability = float(model.predict_proba(scaled)[0, 1])
            probability = min(max(probability, 0.0), 1.0)
            flagged = bool(model.predict(scaled)[0])
            meta = MODEL_META[name]
            evaluation = self.metrics[name]
            metrics = evaluation["metrics"]
            confusion = evaluation["confusion"]
            models.append(
                {
                    "name": name,
                    "short": meta["short"],
                    "kind": meta["kind"],
                    "tagline": meta["tagline"],
                    "description": meta["description"],
                    "accent": meta["accent"],
                    "probability": probability,
                    "percent": probability * 100.0,
                    "flagged": flagged,
                    "status": "Flagged" if flagged else "Not flagged",
                    "metrics": metrics,
                    "confusion": confusion,
                    "caught": confusion["tp"],
                    "stroke_total": confusion["tp"] + confusion["fn"],
                    "false_alarms": confusion["fp"],
                    "non_stroke_total": confusion["tn"] + confusion["fp"],
                }
            )

        primary = next(item for item in models if item["name"] == "Random Forest")
        flagged_count = sum(1 for item in models if item["flagged"])
        consensus = self._consensus(flagged_count, len(models))

        return {
            "disclaimer": DISCLAIMER,
            "input": clean,
            "scored": scored_values,
            "warnings": warnings,
            "models": models,
            "primary": primary,
            "consensus": consensus,
            "context": self._context(clean, scored_values),
            "factors": self._factors(clean),
            "threshold": 0.5,
        }

    @staticmethod
    def _consensus(flagged_count: int, total: int) -> dict[str, Any]:
        if flagged_count == total:
            return {
                "count": flagged_count,
                "total": total,
                "tone": "alert",
                "headline": "All three models flagged this profile",
                "summary": (
                    "Every model placed these details above its default threshold. "
                    "Treat that as a prompt to discuss prevention with a qualified "
                    "clinician, not as a diagnosis."
                ),
            }
        if flagged_count == 0:
            return {
                "count": 0,
                "total": total,
                "tone": "calm",
                "headline": "No model flagged this profile",
                "summary": (
                    "All three models placed these details below their default "
                    "threshold. This does not rule out stroke; keep up routine "
                    "preventive care and speak to a clinician about any concerns."
                ),
            }
        word = "One" if flagged_count == 1 else "Two"
        return {
            "count": flagged_count,
            "total": total,
            "tone": "watch",
            "headline": f"{word} of three models flagged this profile",
            "summary": (
                "The models disagree, which is common with a small and imbalanced "
                "dataset. Read the model-by-model detail as a conversation starter, "
                "not a verdict."
            ),
        }

    def _context(
        self, clean: dict[str, Any], scored: dict[str, float]
    ) -> list[dict[str, str]]:
        medians = self.dataset["medians"]
        stroke_medians = self.dataset["stroke_medians"]
        no_stroke_medians = self.dataset["no_stroke_medians"]
        rows = []

        age = clean["age"]
        rows.append(
            {
                "label": "Age",
                "value": f"{age:g} years",
                "median": f"{medians['age']:.0f} years",
                "reference": "The study includes adults aged 18\u201382; risk rises with age.",
                "note": (
                    f"In this dataset, stroke cases had a median age of "
                    f"{stroke_medians['age']:.0f}, compared with "
                    f"{no_stroke_medians['age']:.0f} for records without stroke."
                ),
            }
        )

        glucose = clean["avg_glucose_level"]
        glucose_note = (
            f"Study median: {medians['avg_glucose_level']:.1f} mg/dL."
        )
        if glucose > self.caps["avg_glucose_level"]:
            glucose_note = (
                f"Above the study limit. The model scored the capped value of "
                f"{scored['avg_glucose_level']:.1f} mg/dL."
            )
        rows.append(
            {
                "label": "Average glucose",
                "value": f"{glucose:g} mg/dL",
                "median": f"{medians['avg_glucose_level']:.1f} mg/dL",
                "reference": "Common adult fasting reference: 70\u201399 mg/dL.",
                "note": glucose_note,
            }
        )

        bmi = clean["bmi"]
        bmi_note = f"Study median: {medians['bmi']:.1f} kg/m²."
        if bmi > self.caps["bmi"]:
            bmi_note = (
                f"Above the study limit. The model scored the capped value of "
                f"{scored['bmi']:.1f} kg/m²."
            )
        rows.append(
            {
                "label": "BMI",
                "value": f"{bmi:g} kg/m²",
                "median": f"{medians['bmi']:.1f} kg/m²",
                "reference": "WHO adult healthy range: 18.5\u201324.9 kg/m².",
                "note": bmi_note,
            }
        )
        return rows

    @staticmethod
    def _factors(clean: dict[str, Any]) -> list[dict[str, Any]]:
        smoking = clean["smoking_status"]
        if smoking == "smokes":
            smoking_active, smoking_note = True, "Currently smokes"
        elif smoking == "formerly smoked":
            smoking_active, smoking_note = True, "Formerly smoked"
        elif smoking == "never smoked":
            smoking_active, smoking_note = False, "Never smoked"
        else:
            smoking_active, smoking_note = False, "Not recorded"
        return [
            {
                "label": "Age 55 or older",
                "active": clean["age"] >= 55,
                "note": "Non-modifiable risk factor" if clean["age"] >= 55 else "Under 55",
            },
            {
                "label": "High blood pressure",
                "active": clean["hypertension"] == "Yes",
                "note": "Selected" if clean["hypertension"] == "Yes" else "Not selected",
            },
            {
                "label": "Heart disease",
                "active": clean["heart_disease"] == "Yes",
                "note": "Selected" if clean["heart_disease"] == "Yes" else "Not selected",
            },
            {
                "label": "Smoking history",
                "active": smoking_active,
                "note": smoking_note,
            },
        ]

    # ------------------------------------------------------------ API / client
    def api_payload(self, assessment: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": True,
            "research_only": True,
            "disclaimer": assessment["disclaimer"],
            "threshold": assessment["threshold"],
            "input": assessment["input"],
            "scored_values": assessment["scored"],
            "warnings": assessment["warnings"],
            "consensus": assessment["consensus"],
            "primary_model": assessment["primary"]["name"],
            "primary_probability": round(assessment["primary"]["probability"], 6),
            "models": [
                {
                    "name": item["name"],
                    "short": item["short"],
                    "flagged": item["flagged"],
                    "probability": round(item["probability"], 6),
                    "metrics": {
                        key: round(value, 6) for key, value in item["metrics"].items()
                    },
                    "confusion": item["confusion"],
                }
                for item in assessment["models"]
            ],
            "context": assessment["context"],
            "factors": assessment["factors"],
        }
