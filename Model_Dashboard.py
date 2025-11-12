import streamlit as st

st.set_page_config(page_title="Model Dashboard", layout="wide")
st.title("📈 Model Performance Dashboard (MLflow)")
st.markdown("""
This page embeds the MLflow dashboard directly. If you ran `mlflow ui` in your terminal
(as per Step 5 instructions), this will display the live experiment tracking server.

**Note:** This only works if you are running both Streamlit and the `mlflow ui` command on the
same machine (e.g., your local computer). The default MLflow address is `http://127.0.0.1:5000`.
""")

mlflow_url = "http://127.0.0.1:5000"

try:
    st.iframe(mlflow_url, height=800, scrolling=True)
except Exception as e:
    st.error(f"Could not embed MLflow dashboard. Error: {e}")
    st.markdown(f"Please open the dashboard manually in your browser: [http://127.0.0.1:5000](http://127.0.0.1:5000)")