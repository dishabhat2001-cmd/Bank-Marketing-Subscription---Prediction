
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ----------------------------------
# 1. Page Configuration
# ----------------------------------

st.set_page_config(
    page_title="Bank Subscription Predictor",
    page_icon="🏦",
    layout="centered"
)

# ----------------------------------
# 2. Load Trained ML Model
# ----------------------------------

MODEL_PATH = Path(__file__).parent / "bank_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file bank_model.pkl not found!")
    st.stop()

# ----------------------------------
# 3. Application Title
# ----------------------------------

st.title("🏦 Bank Marketing Prediction")

st.write(
    "Predict whether a customer is likely "
    "to subscribe to a bank term deposit."
)

st.info("Enter the customer details below.")

# ----------------------------------
# 4. Customer Input Fields
# ----------------------------------

st.subheader("Customer Information")

age = st.number_input(
    "Age", min_value=18, max_value=100, value=35
)

job = st.selectbox(
    "Job",
    [
        "admin.", "blue-collar", "entrepreneur",
        "management", "retired", "services",
        "student", "technician", "unemployed",
        "unknown", "housemaid", "self-employed"
    ]
)

marital = st.selectbox(
    "Marital Status",
    ["married", "single", "divorced"]
)

education = st.selectbox(
    "Education",
    ["primary", "secondary", "tertiary", "unknown"]
)

default = st.selectbox(
    "Credit Default", ["no", "yes"]
)

balance = st.number_input(
    "Account Balance", value=1000
)

housing = st.selectbox(
    "Housing Loan", ["no", "yes"]
)

loan = st.selectbox(
    "Personal Loan", ["no", "yes"]
)

contact = st.selectbox(
    "Contact Type",
    ["cellular", "telephone", "unknown"]
)

day = st.slider(
    "Last Contact Day", 1, 31, 15
)

month = st.selectbox(
    "Last Contact Month",
    [
        "jan", "feb", "mar", "apr",
        "may", "jun", "jul", "aug",
        "sep", "oct", "nov", "dec"
    ]
)

duration = st.number_input(
    "Call Duration (seconds)",
    min_value=0,
    max_value=5000,
    value=200
)

campaign = st.number_input(
    "Campaign Contacts",
    min_value=1,
    max_value=100,
    value=1
)

pdays = st.number_input(
    "Days Since Previous Contact",
    min_value=-1,
    max_value=999,
    value=-1
)

previous = st.number_input(
    "Previous Contacts",
    min_value=0,
    max_value=100,
    value=0
)

poutcome = st.selectbox(
    "Previous Campaign Outcome",
    ["unknown", "failure", "other", "success"]
)

# ----------------------------------
# 5. Prepare Input Data
# ----------------------------------

input_data = pd.DataFrame([{
    "age": age,
    "job": job,
    "marital": marital,
    "education": education,
    "default": default,
    "balance": balance,
    "housing": housing,
    "loan": loan,
    "contact": contact,
    "day": day,
    "month": month,
    "duration": duration,
    "campaign": campaign,
    "pdays": pdays,
    "previous": previous,
    "poutcome": poutcome
}])

# ----------------------------------
# 6. Make Prediction
# ----------------------------------

if st.button("Predict Subscription", type="primary"):

    try:
        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(
            input_data
        )[0][1]

        st.subheader("Prediction Results")

        st.metric(
            "Subscription Probability",
            f"{probability:.2%}"
        )

        if prediction == 1:
            st.success(
                "Customer is likely to subscribe!"
            )
        else:
            st.warning(
                "Customer is unlikely to subscribe."
            )

    except Exception as e:
        st.error(f"Prediction Error: {e}")

# ----------------------------------
# 7. Footer
# ----------------------------------

st.divider()

st.caption(
    "Bank Marketing Prediction | "
    "Machine Learning Project using Random Forest"
)
