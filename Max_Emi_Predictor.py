import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from feature_utils import feature_engineer # Import from our utils file

st.set_page_config(page_title="Max EMI Predictor", layout="wide")
st.title("💰 Maximum EMI Predictor (Regression)")
st.markdown("This tool first assesses eligibility and then predicts the maximum affordable EMI.")

# --- Load ALL Models and Preprocessors ---
@st.cache_resource
def load_all_assets():
    try:
        class_model = joblib.load(os.path.join("models", "class_model.joblib"))
        class_prep = joblib.load(os.path.join("models", "class_preprocessor.joblib"))
        reg_model = joblib.load(os.path.join("models", "reg_model.joblib"))
        reg_prep = joblib.load(os.path.join("models", "reg_preprocessor.joblib"))
        return class_model, class_prep, reg_model, reg_prep
    except FileNotFoundError:
        st.error("One or more model/preprocessor files not found in 'models' folder.")
        return None, None, None, None

class_model, class_prep, reg_model, reg_prep = load_all_assets()

# --- Collect User Inputs (Identical to classification page) ---
st.sidebar.header("Applicant Information")
col1, col2, col3 = st.sidebar.columns(3)
col1.subheader("Personal")
age = col1.number_input("Age", 18, 70, 38)
gender = col1.selectbox("Gender", ['m', 'f'], format_func=lambda x: 'Male' if x == 'm' else 'Female')
marital_status = col1.selectbox("Marital Status", ['Married', 'Single'])
family_size = col1.slider("Family Size", 1, 10, 3)
dependents = col1.slider("Dependents", 0, 10, 2)
col2.subheader("Employment")
education = col2.selectbox("Education", ['Graduate', 'Post Graduate', 'Professional', 'High School'])
monthly_salary = col2.number_input("Monthly Salary", 5000, 1000000, 50000)
employment_type = col2.selectbox("Employment Type", ['Private', 'Government', 'Self-employed'])
years_of_employment = col2.slider("Years of Employment", 0.0, 40.0, 5.0)
company_type = col2.selectbox("Company Type", ['MNC', 'Large Indian', 'Mid-size', 'Startup', 'Small'])
col3.subheader("Finances")
credit_score = col3.slider("Credit Score", 300, 850, 700)
bank_balance = col3.number_input("Bank Balance", 0, 5000000, 150000)
emergency_fund = col3.number_input("Emergency Fund", 0, 2000000, 50000)
existing_loans = col3.selectbox("Existing Loans?", ['Yes', 'No'])
current_emi_amount = col3.number_input("Current EMI Amount", 0, 100000, 0)
st.sidebar.header("Loan & Expense Details")
col4, col5 = st.sidebar.columns(2)
col4.subheader("Loan Request")
requested_amount = col4.number_input("Requested Loan Amount", 10000, 5000000, 200000)
requested_tenure = col4.slider("Requested Tenure (Months)", 6, 84, 24)
emi_scenario = col4.selectbox("Loan Purpose (EMI Scenario)", ['Personal Loan EMI', 'E-commerce Shopping EMI', 'Education EMI', 'Vehicle EMI', 'Home Appliances EMI'])
col5.subheader("Monthly Expenses")
house_type = col5.selectbox("House Type", ['Rented', 'Own', 'Family'])
monthly_rent = col5.number_input("Monthly Rent", 0, 50000, 10000)
school_fees = col5.number_input("School Fees", 0, 50000, 0)
college_fees = col5.number_input("College Fees", 0, 50000, 0)
travel_expenses = col5.number_input("Travel Expenses", 0, 30000, 5000)
groceries_utilities = col5.number_input("Groceries/Utilities", 0, 50000, 10000)
other_monthly_expenses = col5.number_input("Other Monthly Expenses", 0, 30000, 5000)

# --- Prediction Logic ---
if st.sidebar.button("Predict Maximum EMI"):
    if all([class_model, class_prep, reg_model, reg_prep]):
        # 1. Create DataFrame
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
        
        # --- Run Classification First ---
        input_class_processed = class_prep.transform(input_data_fe)
        eligibility_prediction = class_model.predict(input_class_processed)[0]

        st.header("1. Eligibility Assessment")
        if eligibility_prediction == 'Eligible':
            st.success(f"## **Status: {eligibility_prediction}**")
        elif eligibility_prediction == 'High_Risk':
            st.warning(f"## **Status: {eligibility_prediction}**")
        else:
            st.error(f"## **Status: {eligibility_prediction}**")
        
        # --- Run Regression Second ---
        st.header("2. Maximum EMI Prediction")
        if eligibility_prediction == "Not_Eligible":
            st.metric(label="Predicted Maximum EMI", value="₹500")
            st.info("Applicant is 'Not Eligible', defaulting to baseline minimum EMI.")
        else:
            # Use the REGRESSION preprocessor
            input_reg_processed = reg_prep.transform(input_data_fe)
            emi_prediction = reg_model.predict(input_reg_processed)[0]
            
            # Ensure prediction is non-negative
            emi_prediction = max(500, emi_prediction) 
            
            st.metric(label="Predicted Maximum EMI", value=f"₹{emi_prediction:,.2f}")
            st.info("This is the maximum monthly EMI the applicant is likely to be approved for.")

    else:
        st.error("Models not loaded. Please check the logs.")