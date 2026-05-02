import os

import requests
import streamlit as st


API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="Loan Approval MVP", page_icon=":moneybag:", layout="wide")
st.title("Loan Approval MLOps MVP")
st.caption("Estimate if a loan application is likely to be approved.")

FIELD_META = {
    "no_of_dependents": {
        "label": "Number of Dependents",
        "help": "How many family members depend on your income.",
        "default": 2,
    },
    "education": {
        "label": "Education",
        "help": "Highest education level.",
        "default": "Graduate",
        "options": ["Graduate", "Not Graduate"],
    },
    "self_employed": {
        "label": "Self Employed",
        "help": "Are you self-employed?",
        "default": "No",
        "options": ["No", "Yes"],
    },
    "income_annum": {
        "label": "Annual Income",
        "help": "Your total annual income (in same unit as dataset, usually INR).",
        "default": 5_000_000,
    },
    "loan_amount": {
        "label": "Loan Amount",
        "help": "Requested loan amount.",
        "default": 12_000_000,
    },
    "loan_term": {
        "label": "Loan Term (Months)",
        "help": "Loan duration in months.",
        "default": 12,
    },
    "cibil_score": {
        "label": "Credit Score (CIBIL)",
        "help": "Credit score typically between 300 and 900.",
        "default": 760,
    },
    "residential_assets_value": {
        "label": "Residential Assets Value",
        "help": "Estimated value of residential assets.",
        "default": 4_000_000,
    },
    "commercial_assets_value": {
        "label": "Commercial Assets Value",
        "help": "Estimated value of commercial assets.",
        "default": 3_000_000,
    },
    "luxury_assets_value": {
        "label": "Luxury Assets Value",
        "help": "Estimated value of luxury assets.",
        "default": 10_000_000,
    },
    "bank_asset_value": {
        "label": "Bank Assets Value",
        "help": "Total value of bank assets/savings.",
        "default": 4_500_000,
    },
}


def fetch_schema():
    response = requests.get(f"{API_BASE_URL}/schema", timeout=10)
    response.raise_for_status()
    return response.json()


try:
    schema = fetch_schema()
except Exception as exc:
    st.error(f"Could not load schema from backend: {exc}")
    st.stop()


def is_id_field(col: str) -> bool:
    lowered = col.lower()
    return lowered in {"loan_id", "id", "application_id"} or lowered.endswith("_id")


def default_for_col(col: str, is_numeric: bool):
    meta = FIELD_META.get(col, {})
    if "default" in meta:
        return meta["default"]
    return 0.0 if is_numeric else ""


st.subheader("Enter Applicant Details")
st.write("Tip: use **Load Example Applicant** to prefill realistic values.")

if st.button("Load Example Applicant"):
    for col in schema["feature_columns"]:
        st.session_state[f"input_{col}"] = default_for_col(
            col=col, is_numeric=col in schema["numeric_features"]
        )

payload = {}
for col in schema["feature_columns"]:
    if is_id_field(col):
        # Keep ID-like fields out of UI and send a neutral value.
        payload[col] = 0
        continue

    meta = FIELD_META.get(col, {})
    label = meta.get("label", col.replace("_", " ").title())
    help_text = meta.get("help", "")
    key = f"input_{col}"

    if col in schema["numeric_features"]:
        payload[col] = st.number_input(
            label,
            value=float(st.session_state.get(key, default_for_col(col, is_numeric=True))),
            step=1.0,
            help=help_text,
            key=key,
        )
    elif "options" in meta:
        default_value = st.session_state.get(key, meta["default"])
        selected_idx = meta["options"].index(default_value) if default_value in meta["options"] else 0
        payload[col] = st.selectbox(
            label,
            options=meta["options"],
            index=selected_idx,
            help=help_text,
            key=key,
        )
    else:
        payload[col] = st.text_input(
            label,
            value=st.session_state.get(key, default_for_col(col, is_numeric=False)),
            help=help_text,
            key=key,
            placeholder="Enter value",
        )

if st.button("Predict", type="primary"):
    try:
        res = requests.post(
            f"{API_BASE_URL}/predict",
            json={"features": payload},
            timeout=30,
        )
        res.raise_for_status()
        data = res.json()
        st.success(f"Decision: {data['decision']}")
        st.write(f"Approval probability: {data['approval_probability']:.4f}")
        st.json(data["top_shap_contributors"])
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
