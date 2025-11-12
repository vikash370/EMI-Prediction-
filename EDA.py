import streamlit as st
import pandas as pd
import plotly.express as px
import os

st.set_page_config(page_title="Data Exploration", layout="wide")
st.title("📊 Exploratory Data Analysis (EDA)")

# Cache data loading
@st.cache_data
def load_data():
    data_path = os.path.join("data", "emi_prediction_dataset.csv")
    try:
        df = pd.read_csv(data_path)
        return df
    except FileNotFoundError:
        st.error(f"Error: Could not find dataset at {data_path}. Make sure it's in the 'data' folder.")
        return pd.DataFrame()

df = load_data()

if not df.empty:
    st.header("1. EMI Eligibility Distribution")
    st.markdown("Distribution of the primary target variable: **emi_eligibility**.")
    fig1 = px.pie(df, names='emi_eligibility', title='EMI Eligibility Status', hole=0.3)
    st.plotly_chart(fig1, use_container_width=True)

    st.header("2. Eligibility by Key Demographics")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("by **Education Level**")
        fig2 = px.histogram(df, x='education', color='emi_eligibility', barmode='group', text_auto=True)
        st.plotly_chart(fig2, use_container_width=True)
        
    with col2:
        st.markdown("by **Employment Type**")
        fig3 = px.histogram(df, x='employment_type', color='emi_eligibility', barmode='group', text_auto=True)
        st.plotly_chart(fig3, use_container_width=True)

    st.header("3. Financial Variable Analysis")
    st.markdown("Analyzing the relationship between key financial indicators.")
    
    numeric_cols = ['monthly_salary', 'credit_score', 'bank_balance', 'requested_amount', 'max_monthly_emi']
    # Filter for valid data for correlation
    df_corr = df[numeric_cols].dropna()
    df_corr = df_corr.apply(pd.to_numeric, errors='coerce').dropna()

    fig4 = px.imshow(df_corr.corr(), text_auto=True, title="Correlation Heatmap of Financial Variables")
    st.plotly_chart(fig4, use_container_width=True)

    st.header("4. Raw Dataset Sample")
    st.dataframe(df.head(10))