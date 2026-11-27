from pathlib import Path
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "telco_churn.csv"

TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12 mo", "13-24 mo", "25-48 mo", "49-72 mo"]

RENAME = {
    "Zip Code": "ZipCode",
    "Gender": "Gender",
    "Senior Citizen": "SeniorCitizen",
    "Tenure Months": "tenure",
    "Phone Service": "PhoneService",
    "Multiple Lines": "MultipleLines",
    "Internet Service": "InternetService",
    "Online Security": "OnlineSecurity",
    "Online Backup": "OnlineBackup",
    "Device Protection": "DeviceProtection",
    "Tech Support": "TechSupport",
    "Streaming TV": "StreamingTV",
    "Streaming Movies": "StreamingMovies",
    "Paperless Billing": "PaperlessBilling",
    "Payment Method": "PaymentMethod",
    "Monthly Charges": "MonthlyCharges",
    "Total Charges": "TotalCharges",
    "Churn Value": "Churn",          
    "Churn Score": "ChurnScore",
    "Churn Reason": "ChurnReason",
}

DROP = ["Count", "Country", "Lat Long", "Churn Label"]


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    with open(path, encoding="utf-8-sig") as fh:
        first = fh.readline()
    skip = 1 if first.lower().startswith("table") else 0
    return pd.read_csv(path, skiprows=skip)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    df = df.drop(columns=[c for c in DROP if c in df.columns]).rename(columns=RENAME)

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    df["SeniorCitizen"] = df["SeniorCitizen"].map({"Yes": 1, "No": 0}).astype(int)
    df["Churn"] = df["Churn"].astype(int)

    text_cols = [c for c in df.columns
                 if c not in ("CustomerID", "ChurnReason")
                 and not pd.api.types.is_numeric_dtype(df[c])]
    for col in text_cols:
        df[col] = df[col].replace({"No internet service": "No", "No phone service": "No"})

    return df.drop_duplicates(subset="CustomerID")


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TenureGroup"] = pd.cut(df["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS).astype(str)
    df["MonthlyRevenue"] = df["MonthlyCharges"]
    df["TotalRevenue"] = df["TotalCharges"]
    df["IsLongTermContract"] = df["Contract"].isin(["One year", "Two year"]).astype(int)
    df["SeniorCitizenLabel"] = df["SeniorCitizen"].map({1: "Senior", 0: "Non-senior"})
    df["ChurnLabel"] = df["Churn"].map({1: "Churned", 0: "Retained"})
    return df


def get_clean_data(path: Path = DATA_PATH) -> pd.DataFrame:
    return engineer(clean(load_raw(path)))


if __name__ == "__main__":
    d = get_clean_data()
    print(d.shape)
    print(d.dtypes)
    print("Missing values per column (only ChurnReason should show):")
    print(d.isna().sum()[lambda s: s > 0])
    print("Churn rate:", round(d["Churn"].mean(), 4))