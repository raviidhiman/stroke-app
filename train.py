"""Retrains the notebook's three models and saves them to model.joblib."""
import joblib, numpy as np, pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

df = pd.read_csv("brain_stroke_dataset.csv")
encoders = {}
for c in ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]:
    encoders[c] = LabelEncoder()
    df[c] = encoders[c].fit_transform(df[c])

caps = {"bmi": df.bmi.quantile(0.95)}
q1, q3 = df.avg_glucose_level.quantile([0.25, 0.75])
caps["avg_glucose_level"] = q3 + 1.5 * (q3 - q1)
for c, v in caps.items():
    df[c] = df[c].clip(upper=v)

X, y = df.drop(columns="stroke"), df.stroke
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
A, B = scaler.fit_transform(Xtr), scaler.transform(Xte)
As, ys = SMOTE(random_state=42).fit_resample(A, ytr)

specs = {
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=11, random_state=42),
    "SVM": SVC(kernel="rbf", probability=True, random_state=42),
}
models, stats = {}, {}
for name, m in specs.items():
    # honest CV: scaling and SMOTE are redone inside every fold
    cv = cross_val_score(make_pipeline(StandardScaler(), SMOTE(random_state=42), m), Xtr, ytr, cv=5).mean()
    m.fit(As, ys)
    pred = m.predict(B)
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    auc = roc_auc_score(yte, m.predict_proba(B)[:, 1])
    models[name] = m
    stats[name] = {"caught": int(tp), "total": int(tp + fn), "false_alarms": int(fp)}
    print(f"{name}: acc={accuracy_score(yte, pred):.4f} auc={auc:.4f} honest_cv={cv:.4f} caught={tp}/{tp+fn} false_alarms={fp}")

joblib.dump({"models": models, "stats": stats, "scaler": scaler, "encoders": encoders,
             "caps": caps, "columns": list(X.columns)}, "model.joblib", compress=3)
