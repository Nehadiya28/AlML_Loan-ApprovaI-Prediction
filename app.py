import streamlit as st
import pandas as pd
import joblib

# Load model and scaler (same artifacts that were used during training)
model = joblib.load("loan_model_lr.joblib")
scaler = joblib.load("scaler.joblib")

st.title("🏦 Loan Approval Prediction System")
st.write("Enter applicant details below to check loan eligibility.")

# -----------------------------
# USER INPUTS
# -----------------------------

no_of_dependents = st.number_input("Number of Dependents", min_value=0, max_value=10, value=1)
income_annum = st.number_input("Annual Income (₹)", min_value=0, value=500000)
loan_amount = st.number_input("Loan Amount (₹)", min_value=0, value=200000)
loan_term = st.number_input("Loan Term (in months)", min_value=1, value=12)
cibil_score = st.number_input("CIBIL Score", min_value=300, max_value=900, value=750)

residential_assets_value = st.number_input("Residential Assets Value (₹)", min_value=0, value=300000)
commercial_assets_value = st.number_input("Commercial Assets Value (₹)", min_value=0, value=0)
luxury_assets_value = st.number_input("Luxury Assets Value (₹)", min_value=0, value=50000)
bank_asset_value = st.number_input("Bank Asset Value (₹)", min_value=0, value=200000)

education = st.selectbox("Education Level", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["Yes", "No"])

# -----------------------------
# BUILD INPUT DATAFRAME
# -----------------------------

df_input = pd.DataFrame({
    "no_of_dependents": [no_of_dependents],
    "income_annum": [income_annum],
    "loan_amount": [loan_amount],
    "loan_term": [loan_term],
    "cibil_score": [cibil_score],
    "residential_assets_value": [residential_assets_value],
    "commercial_assets_value": [commercial_assets_value],
    "luxury_assets_value": [luxury_assets_value],
    "bank_asset_value": [bank_asset_value],
})

# -----------------------------
# FEATURE ENGINEERING
# -----------------------------

df_input["total_assets"] = (
    df_input["residential_assets_value"]
    + df_input["commercial_assets_value"]
    + df_input["luxury_assets_value"]
    + df_input["bank_asset_value"]
)

df_input["loan_to_income"] = df_input["loan_amount"] / (df_input["income_annum"] + 1)
df_input["assets_to_loan"] = df_input["total_assets"] / (df_input["loan_amount"] + 1)
df_input["high_debt_flag"] = (df_input["loan_to_income"] > 0.4).astype(int)

# -----------------------------
# MATCH TRAINING ONE-HOT ENCODING
# -----------------------------

df_input["education_Not Graduate"] = 1 if education == "Not Graduate" else 0
df_input["self_employed_Yes"] = 1 if self_employed == "Yes" else 0

# -----------------------------
# MATCH EXACT COLUMN ORDER USED IN TRAINING
# -----------------------------

final_order = [
    "no_of_dependents",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
    "total_assets",
    "loan_to_income",
    "assets_to_loan",
    "high_debt_flag",
    "education_Not Graduate",
    "self_employed_Yes",
]

df_input = df_input[final_order]

# -----------------------------
# SCALE NUMERIC COLUMNS
# -----------------------------

num_cols = [
    "no_of_dependents",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
    "total_assets",
    "loan_to_income",
    "assets_to_loan",
]

df_input[num_cols] = scaler.transform(df_input[num_cols])

# -----------------------------
# PREDICTION (WITH STRICT RULES)
# -----------------------------

# More conservative probability threshold
threshold = 0.7

if st.button("Predict Loan Approval"):
    # Model probability of approval
    proba = model.predict_proba(df_input)[0][1]

    # Business safety rules: auto‑reject if basic risk conditions are bad
    loan_to_income_value = df_input["loan_to_income"].iloc(0)[0]

    auto_reject = False
    reasons = []

    # Example rules – tweak as needed for your use‑case
    if income_annum < 100000:
        auto_reject = True
        reasons.append("Very low annual income")

    if loan_to_income_value > 0.6:
        auto_reject = True
        reasons.append("Loan amount is high compared to income")

    # Final decision: must pass both rules and probability threshold
    if (not auto_reject) and (proba >= threshold):
        msg = f"🎉 Loan Approved (Model Probability: {proba:.2f})"
        st.success(msg)
    else:
        detail = "; ".join(reasons) if reasons else "Model probability below safe threshold"
        msg = f"❌ Loan Rejected (Model Probability: {proba:.2f}). Reason: {detail}."
        st.error(msg)
