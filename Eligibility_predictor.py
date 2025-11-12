import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from feature_utils import feature_engineer # Import from our utils file

st.set_page_config(page_title="Eligibility Predictor", layout="wide")
st.title("✅ EMI Eligibility Predictor (Classification)")
st.markdown("Enter applicant details in the sidebar to predict their loan eligibility.")

# --- Load Model and Preprocessor ---
@st.cache_resource
def load_assets():
    try:
        model = joblib.load(os.path.join("models", "class_model.joblib"))
        preprocessor = joblib.load(os.path.join("models", "class_preprocessor.joblib"))
        return model, preprocessor
    except FileNotFoundError:
        st.error("Model or preprocessor not found. Make sure 'class_model.joblib' and 'class_preprocessor.joblib' are in the 'models' folder.")
        return None, None

model, preprocessor = load_assets()

# --- Collect User Inputs ---
st.sidebar.header("Applicant Information")

# Split inputs into columns for better layout
col1, col2, col3 = st.sidebar.columns(3)

# --- Column 1: Personal ---
col1.subheader("Personal")
age = col1.number_input("Age", 18, 70, 38)
gender = col1.selectbox("Gender", ['m', 'f'], format_func=lambda x: 'Male' if x == 'm' else 'Female')
marital_status = col1.selectbox("Marital Status", ['Married', 'Single'])
family_size = col1.slider("Family Size", 1, 10, 3)
dependents = col1.slider("Dependents", 0, 10, 2)

# --- Column 2: Employment & Financial ---
col2.subheader("Employment")
education = col2.selectbox("Education", ['Graduate', 'Post Graduate', 'Professional', 'High School'])
monthly_salary = col2.number_input("Monthly Salary", 5000, 1000000, 50000)
employment_type = col2.selectbox("Employment Type", ['Private', 'Government', 'Self-employed'])
years_of_employment = col2.slider("Years of Employment", 0.0, 40.0, 5.0)
company_type = col2.selectbox("Company Type", ['MNC', 'Large Indian', 'Mid-size', 'Startup', 'Small'])

# --- Column 3: Assets & Debts ---
col3.subheader("Finances")
credit_score = col3.slider("Credit Score", 300, 850, 700)
bank_balance = col3.number_input("Bank Balance", 0, 5000000, 150000)
emergency_fund = col3.number_input("Emergency Fund", 0, 2000000, 50000)
existing_loans = col3.selectbox("Existing Loans?", ['Yes', 'No'])
current_emi_amount = col3.number_input("Current EMI Amount", 0, 100000, 0)

st.sidebar.header("Loan & Expense Details")
col4, col5 = st.sidebar.columns(2)

# --- Column 4: Loan ---
col4.subheader("Loan Request")
requested_amount = col4.number_input("Requested Loan Amount", 10000, 5000000, 200000)
requested_tenure = col4.slider("Requested Tenure (Months)", 6, 84, 24)
emi_scenario = col4.selectbox("Loan Purpose (EMI Scenario)", ['Personal Loan EMI', 'E-commerce Shopping EMI', 'Education EMI', 'Vehicle EMI', 'Home Appliances EMI'])

# --- Column 5: Expenses ---
col5.subheader("Monthly Expenses")
house_type = col5.selectbox("House Type", ['Rented', 'Own', 'Family'])
monthly_rent = col5.number_input("Monthly Rent", 0, 50000, 10000)
school_fees = col5.number_input("School Fees", 0, 50000, 0)
college_fees = col5.number_input("College Fees", 0, 50000, 0)
travel_expenses = col5.number_input("Travel Expenses", 0, 30000, 5000)
groceries_utilities = col5.number_input("Groceries/Utilities", 0, 50000, 10000)
other_monthly_expenses = col5.number_input("Other Monthly Expenses", 0, 30000, 5000)

# --- Prediction Logic ---
if st.sidebar.button("Assess Eligibility"):
    if model is not None and preprocessor is not None:
        # 1. Create a DataFrame from the inputs
        input_data = pd.DataFrame({
            'age': [age], 'gender': [gender], 'marital_status': [marital_status], 'education': [education],
            'monthly_salary': [monthly_salary], 'employment_type': [employment_type], 
            'years_of_employment': [years_of_employment], 'company_type': [company_type],
            'house_type': [house_type], 'monthly_rent': [monthly_rent], 'family_size': [family_size],
            'dependents': [dependents], 'school_fees': [school_fees], 'college_fees': [college_fees],
            'travel_expenses': [travel_expenses], 'groceries_utilities': [groceries_utilities],
            'other_monthly_expenses': [other_monthly_expenses], 'existing_loans': [existing_loans],
            'current_emi_amount': [current_emi_amount], 'credit_score': [credit_score],
            'bank_balance': [bank_balance], 'emergency_fund': [emergency_fund],
            'emi_scenario': [emi_scenario], 'requested_amount': [requested_amount],
            'requested_tenure': [requested_tenure]
        })

        # 2. Apply Feature Engineering
        input_data_fe = feature_engineer(input_data)
        
        # 3. Apply Preprocessing
        input_processed = preprocessor.transform(input_data_fe)
        
        # 4. Predict
        prediction = model.predict(input_processed)[0]
        probability = model.predict_proba(input_processed)
        
        # 5. Display Results
        st.header("Risk Assessment Result")
        
        if prediction == 'Eligible':
            st.success(f"## **Result: {prediction}**")
        elif prediction == 'High_Risk':
            st.warning(f"## **Result: {prediction}**")
        else:
            st.error(f"## **Result: {prediction}**")

        st.subheader("Prediction Probabilities")
        probs_df = pd.DataFrame(probability, columns=model.classes_, index=["Probability"])
        st.dataframe(probs_df.style.format("{:.2%}"))

    else:
        st.error("Models not loaded. Please check the logs.")