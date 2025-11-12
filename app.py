import streamlit as st

st.set_page_config(
    page_title="EMI Predictor AI",
    page_icon="🔮",
    layout="wide"
)

st.title("🔮 EMIPredict AI: Intelligent Financial Risk Assessment")
st.image("https://images.unsplash.com/photo-1639322537228-f721b3a32117?q=80&w=1932&auto=format&fit=crop", use_column_width=True)

st.header("Project Overview")
st.markdown("""
This platform provides a comprehensive financial risk assessment solution for EMI (Equated Monthly Instalment) prediction, as outlined in our project. It addresses two key machine learning challenges:

1.  **Classification:** Predicting an applicant's EMI eligibility (`Eligible`, `High_Risk`, `Not_Eligible`).
2.  **Regression:** Predicting the maximum EMI amount an applicant can afford.

This system uses a dataset of over 400,000 records and integrates with MLflow for model experiment tracking, all deployed as an interactive Streamlit web application.
""")

st.subheader("How to Use This Platform")
st.markdown("""
Navigate using the sidebar on the left to access the different modules:

-   **Data Exploration (📊):** View interactive visualizations and statistical summaries of the training data.
-   **Eligibility Predictor (✅):** Enter an applicant's details to get a real-time prediction of their loan eligibility.
-   **Max EMI Predictor (💰):** Get a prediction for the maximum affordable EMI for an applicant.
-   **Model Dashboard (📈):** View the live MLflow dashboard comparing all trained model experiments.
""")

st.sidebar.success("Select a module above to begin.")