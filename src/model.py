from pathlib import Path
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from src.data_processing import get_clean_data

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "churn_model.joblib"
NUMERIC = ["tenure", "MonthlyCharges"]
CATEGORICAL = ["Contract", "InternetService", "PaymentMethod"]
FEATURES = NUMERIC + CATEGORICAL

def build_pipeline(kind:str = 'logreg') -> Pipeline: 
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
    ])
    if kind == 'rf':
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=-1)
    else:
        clf = LogisticRegression(class_weight="balanced", max_iter=1000)    

    return Pipeline([("pre", pre), ("clf", clf)])  

def train(kind: str= "logreg", save: bool = True) -> dict:
    df = get_clean_data()
    X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df["Churn"], test_size=0.2, stratify=df["Churn"], random_state=42)
    pipe = build_pipeline(kind).fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    metrics = {"model": kind, "roc_auc": round(roc_auc_score(y_test, proba), 4)}
    print(classification_report(y_test, pipe.predict(X_test)))
    if save:
        MODEL_PATH.parent.mkdir(exist_ok = True)
        joblib.dump(pipe, MODEL_PATH)
    return metrics

def load_model() -> Pipeline:
    if not MODEL_PATH.exists(): 
        train()
    return joblib.load(MODEL_PATH)

def predict_churn(model: Pipeline, tenure: int, contract: str, monthly_charges: float, internet_service: str, payment_method: str) -> float:
    row = pd.DataFrame([{"tenure": tenure, "Contract": contract, "MonthlyCharges": monthly_charges, "InternetService": internet_service, "PaymentMethod": payment_method}])
    return float(model.predict_proba(row)[0, 1])

def risk_band(p: float) -> str:
    return "HIGH" if p >= 0.6 else "MEDIUM" if p >= 0.3 else "LOW"


if __name__ == "__main__":
    print(train("logreg"))
    print(train("rf", save=False))