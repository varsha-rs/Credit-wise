"""ML training, EDA statistics, and prediction helpers for CreditWise."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

OHE_COLS = [
    "Employment_Status",
    "Marital_Status",
    "Loan_Purpose",
    "Property_Area",
    "Gender",
    "Employer_Category",
]

RADAR_BOUNDS = [
    ("Credit_Score", 550.0, 799.0, False),
    ("Applicant_Income", 2009.0, 19988.0, False),
    ("DTI_Ratio", 0.1, 0.6, True),
    ("Savings", 65.0, 19996.0, False),
    ("Collateral_Value", 36.0, 49954.0, False),
    ("Loan_Amount", 1015.0, 39995.0, True),
]


class CreditWiseEngine:
    """Encapsulates dataset loading, preprocessing, EDA metrics, and ML models."""

    def __init__(self, csv_path: str = "loan_approval_data.csv") -> None:
        self.csv_path = csv_path
        self.raw_df = pd.read_csv(csv_path)
        self.raw_df.columns = [c.strip() for c in self.raw_df.columns]

        self.clean_df = self._impute_dataframe(self.raw_df.copy())
        self.le_edu = LabelEncoder()
        self.le_target = LabelEncoder()
        self.ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
        self.scaler = StandardScaler()

        self.feature_columns: list[str] = []
        self.models: dict[str, Any] = {}
        self.model_metrics: dict[str, dict[str, float]] = {}

        self._train_models()

    @staticmethod
    def _impute_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        cat_cols = df.select_dtypes(include=["object", "string", "category"]).columns
        num_cols = df.select_dtypes(include=["number"]).columns
        if len(num_cols) > 0:
            df[num_cols] = SimpleImputer(strategy="mean").fit_transform(df[num_cols])
        if len(cat_cols) > 0:
            df[cat_cols] = SimpleImputer(strategy="most_frequent").fit_transform(df[cat_cols])
        return df

    def _encode_features(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        work = df.copy()
        if "Applicant_ID" in work.columns:
            work = work.drop(columns=["Applicant_ID"])

        if fit:
            work["Education_Level"] = self.le_edu.fit_transform(work["Education_Level"])
            encoded = self.ohe.fit_transform(work[OHE_COLS])
        else:
            work["Education_Level"] = self.le_edu.transform(work["Education_Level"])
            encoded = self.ohe.transform(work[OHE_COLS])

        encoded_df = pd.DataFrame(
            encoded,
            columns=self.ohe.get_feature_names_out(OHE_COLS),
            index=work.index,
        )
        work = pd.concat([work.drop(columns=OHE_COLS), encoded_df], axis=1)
        work["DTI_Ratio_sq"] = work["DTI_Ratio"] ** 2
        work["Credit_Score_sq"] = work["Credit_Score"] ** 2
        return work

    def _train_models(self) -> None:
        df = self._encode_features(self.clean_df, fit=True)
        y = self.le_target.fit_transform(df["Loan_Approved"])
        X = df.drop(columns=["Loan_Approved", "Credit_Score", "DTI_Ratio"])
        self.feature_columns = list(X.columns)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        candidates = [
            ("KNN (k=5)", KNeighborsClassifier(n_neighbors=5)),
            ("Logistic Regression", LogisticRegression()),
            ("Naive Bayes", GaussianNB()),
        ]

        for name, estimator in candidates:
            estimator.fit(X_train_scaled, y_train)
            y_pred = estimator.predict(X_test_scaled)
            self.models[name] = estimator
            self.model_metrics[name] = {
                "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "F1 Score": round(float(f1_score(y_test, y_pred)), 4),
                "Precision": round(float(precision_score(y_test, y_pred)), 4),
                "Recall": round(float(recall_score(y_test, y_pred)), 4),
            }

    def _payload_to_row(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "Applicant_Income": float(payload["applicant_income"]),
            "Coapplicant_Income": float(payload["coapplicant_income"]),
            "Employment_Status": str(payload["employment_status"]),
            "Age": float(payload["age"]),
            "Marital_Status": str(payload["marital_status"]),
            "Dependents": float(payload["dependents"]),
            "Credit_Score": float(payload["credit_score"]),
            "Existing_Loans": float(payload["existing_loans"]),
            "DTI_Ratio": float(payload["dti_ratio"]),
            "Savings": float(payload["savings"]),
            "Collateral_Value": float(payload["collateral_value"]),
            "Loan_Amount": float(payload["loan_amount"]),
            "Loan_Term": float(payload["loan_term"]),
            "Loan_Purpose": str(payload["loan_purpose"]),
            "Property_Area": str(payload["property_area"]),
            "Education_Level": str(payload["education_level"]),
            "Gender": str(payload["gender"]),
            "Employer_Category": str(payload["employer_category"]),
        }

    def _prepare_vector(self, row: dict[str, Any]) -> np.ndarray:
        frame = pd.DataFrame([row])
        encoded = self._encode_features(frame, fit=False)
        X = encoded.drop(columns=["Credit_Score", "DTI_Ratio"])[self.feature_columns]
        return self.scaler.transform(X)

    def get_stats(self) -> dict[str, Any]:
        total = int(len(self.clean_df))
        approved = int((self.clean_df["Loan_Approved"] == "Yes").sum())
        rejected = int((self.clean_df["Loan_Approved"] == "No").sum())
        return {
            "total": total,
            "approved": approved,
            "rejected": rejected,
            "approval_rate": round((approved / total) * 100, 1) if total else 0.0,
            "features": int(len(self.raw_df.columns)),
        }

    def get_analysis(self) -> dict[str, Any]:
        df = self.clean_df
        vc_approval = df["Loan_Approved"].value_counts()
        vc_edu = df["Education_Level"].value_counts()
        vc_emp = df["Employment_Status"].value_counts()
        vc_purpose = df["Loan_Purpose"].value_counts()

        inc_counts, inc_edges = np.histogram(df["Applicant_Income"], bins=20)
        cs_counts, cs_edges = np.histogram(df["Credit_Score"], bins=20)

        inc_by_app = df.groupby("Loan_Approved")["Applicant_Income"].mean()
        cs_by_app = df.groupby("Loan_Approved")["Credit_Score"].mean()

        return {
            "pie": {
                "labels": ["No", "Yes"],
                "values": [int(vc_approval.get("No", 0)), int(vc_approval.get("Yes", 0))],
            },
            "education": {
                "labels": vc_edu.index.tolist(),
                "values": [int(v) for v in vc_edu.values],
            },
            "employment": {
                "labels": vc_emp.index.tolist(),
                "values": [int(v) for v in vc_emp.values],
            },
            "loan_purpose": {
                "labels": vc_purpose.index.tolist(),
                "values": [int(v) for v in vc_purpose.values],
            },
            "income_hist": {
                "labels": [f"{int(inc_edges[i]):,}" for i in range(len(inc_counts))],
                "values": [int(v) for v in inc_counts],
            },
            "credit_hist": {
                "labels": [str(int(cs_edges[i])) for i in range(len(cs_counts))],
                "values": [int(v) for v in cs_counts],
            },
            "income_by_approval": {
                "labels": ["No", "Yes"],
                "values": [
                    round(float(inc_by_app.get("No", 0))),
                    round(float(inc_by_app.get("Yes", 0))),
                ],
            },
            "credit_by_approval": {
                "labels": ["No", "Yes"],
                "values": [
                    round(float(cs_by_app.get("No", 0)), 1),
                    round(float(cs_by_app.get("Yes", 0)), 1),
                ],
            },
        }

    def get_radar_averages(self) -> list[float]:
        approved_df = self.clean_df[self.clean_df["Loan_Approved"] == "Yes"]
        averages: list[float] = []
        for col, lo, hi, invert in RADAR_BOUNDS:
            norm = ((approved_df[col] - lo) / (hi - lo)).clip(0.0, 1.0)
            if invert:
                norm = 1.0 - norm
            averages.append(round(float(norm.mean()), 4))
        return averages

    def get_random_sample(self) -> dict[str, Any]:
        row = self.clean_df.sample(n=1).iloc[0]
        return {
            "applicant_income": int(round(float(row["Applicant_Income"]))),
            "coapplicant_income": int(round(float(row["Coapplicant_Income"]))),
            "credit_score": int(round(float(row["Credit_Score"]))),
            "dti_ratio": round(float(row["DTI_Ratio"]), 2),
            "savings": int(round(float(row["Savings"]))),
            "collateral_value": int(round(float(row["Collateral_Value"]))),
            "age": int(round(float(row["Age"]))),
            "dependents": int(round(float(row["Dependents"]))),
            "existing_loans": int(round(float(row["Existing_Loans"]))),
            "loan_amount": int(round(float(row["Loan_Amount"]))),
            "loan_term": int(round(float(row["Loan_Term"]))),
            "gender": str(row["Gender"]),
            "marital_status": str(row["Marital_Status"]),
            "education_level": str(row["Education_Level"]),
            "employment_status": str(row["Employment_Status"]),
            "employer_category": str(row["Employer_Category"]),
            "loan_purpose": str(row["Loan_Purpose"]),
            "property_area": str(row["Property_Area"]),
            "actual_label": str(row["Loan_Approved"]),
        }

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        X_vec = self._prepare_vector(self._payload_to_row(payload))
        model = self.models["Naive Bayes"]
        pred = int(model.predict(X_vec)[0])
        proba = model.predict_proba(X_vec)[0]
        return {
            "prediction": pred,
            "result_label": "APPROVED" if pred == 1 else "REJECTED",
            "approved_prob": round(float(proba[1]) * 100, 2),
            "rejected_prob": round(float(proba[0]) * 100, 2),
        }

    def predict_all(self, payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
        X_vec = self._prepare_vector(self._payload_to_row(payload))
        results: dict[str, dict[str, Any]] = {}
        for name, model in self.models.items():
            pred = int(model.predict(X_vec)[0])
            proba = model.predict_proba(X_vec)[0]
            results[name] = {
                "prediction": pred,
                "approved_prob": round(float(proba[1]) * 100, 1),
                "rejected_prob": round(float(proba[0]) * 100, 1),
            }
        return results

    def suggest_improvements(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        base_row = self._payload_to_row(payload)
        model = self.models["Naive Bayes"]
        if int(model.predict(self._prepare_vector(base_row))[0]) == 1:
            return []

        specs = [
            ("Credit_Score", "Credit Score", "📈", "increase", 799, 5, lambda a, b: f"Increase from {int(a)} to {int(b)}"),
            ("DTI_Ratio", "DTI Ratio", "📉", "decrease", 0.10, 0.01, lambda a, b: f"Reduce from {a:.2f} to {b:.2f}"),
            ("Applicant_Income", "Applicant Income", "💰", "increase", 19988, 500, lambda a, b: f"Increase from ₹{int(a):,} to ₹{int(b):,}"),
            ("Savings", "Savings", "🏦", "increase", 19996, 500, lambda a, b: f"Increase from ₹{int(a):,} to ₹{int(b):,}"),
            ("Collateral_Value", "Collateral Value", "🏠", "increase", 49954, 1000, lambda a, b: f"Increase from ₹{int(a):,} to ₹{int(b):,}"),
            ("Loan_Amount", "Loan Amount", "💳", "decrease", 1015, 500, lambda a, b: f"Reduce from ₹{int(a):,} to ₹{int(b):,}"),
        ]

        suggestions: list[dict[str, Any]] = []
        for col, label, icon, direction, limit, step, fmt in specs:
            current = float(base_row[col])
            candidate = current
            steps_count = int(abs(limit - current) / step) + 1
            for _ in range(steps_count):
                candidate = min(candidate + step, limit) if direction == "increase" else max(candidate - step, limit)
                if round(candidate, 4) == round(current, 4):
                    break
                test_row = dict(base_row)
                test_row[col] = round(candidate, 2) if col == "DTI_Ratio" else round(candidate)
                if int(model.predict(self._prepare_vector(test_row))[0]) == 1:
                    suggestions.append(
                        {
                            "field": label,
                            "icon": icon,
                            "current": current,
                            "needed": test_row[col],
                            "change": fmt(current, test_row[col]),
                        }
                    )
                    break
                if candidate == limit:
                    break
            if len(suggestions) >= 4:
                break

        return suggestions


def create_engine() -> CreditWiseEngine:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "loan_approval_data.csv")
    return CreditWiseEngine(csv_path=csv_path)
