import os
import requests
import streamlit as st
st.set_page_config(page_title="Churn DataOps Dashboard", layout="wide")
st.title("Customer Churn | Cloud DataOps")
st.caption("Live monitoring of automated 2-minute preprocessing, EDA and model training")
base = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

def fetch(endpoint):
    try:
        response = requests.get(base + endpoint, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as e:
        st.error(f"API unavailable: {e}")
        return None

if st.button("Refresh dashboard"):
    st.rerun()
health = fetch("/health")
status = fetch("/pipeline/status")
metrics = fetch("/model/metrics")
if health:
    st.write("API health:", health)
if status:
    run = status["latest_run"]
    if run:
        a, b, c = st.columns(3)
        a.metric("Latest run", str(run["id"]))
        b.metric("Status", run["status"])
        c.metric("Records", str(run["rows"] or "-"))
        st.caption(f"Started: {run['started_at']} | Finished: {run['finished_at']}")
    else:
        st.info("No pipeline run yet. Start the worker.")
if metrics:
    m = metrics["metrics"]
    a, b, c = st.columns(3)
    a.metric("Accuracy", f"{m['accuracy']:.1%}")
    b.metric("F1 score", f"{m['f1']:.3f}")
    c.metric("ROC AUC", f"{m['roc_auc']:.3f}")
    st.subheader("Feature importance (held-out permutation)")
    st.bar_chart(metrics["feature_importance"])
report = fetch("/eda/report")
if report:
    st.subheader("Dataset quality")
    st.write("Missing values:", report["missing_values"])
    st.write("Churn rate by contract:", report["churn_by_contract"])
    st.write("Tenure bins:", report["tenure_bins"])
    st.write("Numeric correlations:", report["correlation"])
    st.write("Data types:", report["data_types"])
    with st.expander("Summary statistics"):
        st.json(report["summary_statistics"])
st.subheader("Execution history")
runs = fetch("/pipeline/runs")
if runs:
    st.dataframe(runs["runs"], use_container_width=True)
st.subheader("Application details")
flow = fetch("/flow")
deploy = fetch("/deployment")
if flow: st.json(flow)
if deploy: st.json(deploy)
st.caption("Interactive API documentation: http://localhost:8000/docs when running locally")
