import pandas as pd
import numpy as np

def feature_engineer(data):
    """Creates new features based on the project plan."""
    df_fe = data.copy()
    
    # Handle potential 0s for division
    safe_salary = df_fe['monthly_salary'] + 1e-6
    safe_requested_amount = df_fe['requested_amount'] + 1e-6
    
    # 1. Total Monthly Expenses (Helper feature)
    expense_cols = ['monthly_rent', 'school_fees', 'college_fees', 'travel_expenses', 
                    'groceries_utilities', 'other_monthly_expenses', 'current_emi_amount']
    # Ensure all expense columns are present and numeric
    for col in expense_cols:
        if col not in df_fe.columns:
            df_fe[col] = 0
        df_fe[col] = pd.to_numeric(df_fe[col], errors='coerce').fillna(0)

    df_fe['total_monthly_expenses'] = df_fe[expense_cols].sum(axis=1)

    # 2. Debt-to-Income (DTI) Ratio
    df_fe['dti_ratio'] = (pd.to_numeric(df_fe['current_emi_amount'], errors='coerce').fillna(0) + 
                          pd.to_numeric(df_fe['monthly_rent'], errors='coerce').fillna(0)) / safe_salary
    
    # 3. Expense-to-Income Ratio
    df_fe['expense_to_income_ratio'] = df_fe['total_monthly_expenses'] / safe_salary

    # 4. Affordability Ratio (Savings vs. Loan)
    df_fe['affordability_ratio'] = (pd.to_numeric(df_fe['bank_balance'], errors='coerce').fillna(0) + 
                                    pd.to_numeric(df_fe['emergency_fund'], errors='coerce').fillna(0)) / safe_requested_amount
    
    # 5. Risk Scoring Feature (Simple example)
    norm_credit = pd.to_numeric(df_fe['credit_score'], errors='coerce').fillna(500) / 850
    norm_stability = pd.to_numeric(df_fe['years_of_employment'], errors='coerce').fillna(0) / 40
    df_fe['risk_score'] = (norm_credit * 0.6) + (norm_stability * 0.4)
    
    # 6. Interaction Feature (Salary and Credit Score)
    df_fe['salary_x_credit'] = pd.to_numeric(df_fe['monthly_salary'], errors='coerce').fillna(0) * \
                               pd.to_numeric(df_fe['credit_score'], errors='coerce').fillna(0)

    return df_fe