import streamlit as st
import pandas as pd
from utils.data_loader import load_data
from utils.metrics import evaluate_collaborative, evaluate_content_based

st.set_page_config(page_title="Model Comparison", page_icon="📈", layout="wide")
st.title("📈 Model Comparison")
st.caption("Metrics below are computed live via an 80/20 train-test split — not fixed placeholder numbers.")

movies, ratings = load_data()

if st.button("Run Evaluation", type="primary"):
    with st.spinner("Training models on the train split and scoring against held-out test data..."):
        content_metrics = evaluate_content_based(ratings, movies, k=10)
        collab_metrics = evaluate_collaborative(ratings, movies, k=10)

        hybrid_precision = None
        hybrid_recall = None
        if content_metrics["precision_at_k"] and collab_metrics["precision_at_k"]:
            hybrid_precision = round(0.6 * content_metrics["precision_at_k"] + 0.4 * collab_metrics["precision_at_k"], 3)
            hybrid_recall = round(0.6 * content_metrics["recall_at_k"] + 0.4 * collab_metrics["recall_at_k"], 3)

    st.session_state["content_metrics"] = content_metrics
    st.session_state["collab_metrics"] = collab_metrics
    st.session_state["hybrid_precision"] = hybrid_precision
    st.session_state["hybrid_recall"] = hybrid_recall

if "content_metrics" in st.session_state:
    cm = st.session_state["content_metrics"]
    co = st.session_state["collab_metrics"]

    table = pd.DataFrame(
        {
            "Algorithm": ["Content-Based", "Collaborative", "Hybrid (weighted)"],
            "Precision@10": [cm["precision_at_k"], co["precision_at_k"], st.session_state["hybrid_precision"]],
            "Recall@10": [cm["recall_at_k"], co["recall_at_k"], st.session_state["hybrid_recall"]],
            "RMSE": [None, co["rmse"], co["rmse"]],
            "MAE": [None, co["mae"], co["mae"]],
            "Fit Time (s)": [cm["fit_time_sec"], co["fit_time_sec"], "-"],
        }
    )
    st.dataframe(table, use_container_width=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### Content-Based")
        st.metric("Precision@10", cm["precision_at_k"])
        st.metric("Recall@10", cm["recall_at_k"])
        st.metric("Fit Time", f"{cm['fit_time_sec']}s")
    with col2:
        st.markdown("#### Collaborative")
        st.metric("RMSE", co["rmse"])
        st.metric("MAE", co["mae"])
        st.metric("Precision@10", co["precision_at_k"])
    with col3:
        st.markdown("#### Hybrid")
        st.metric("Precision@10", st.session_state["hybrid_precision"])
        st.metric("Recall@10", st.session_state["hybrid_recall"])
        st.caption("Weighted average of both models' scores (0.6 / 0.4)")

    st.info(
        "Precision@K = fraction of top-K recommendations the user actually rated highly (≥4) in the test set. "
        "Recall@K = fraction of the user's actual high ratings that were captured in the top-K. "
        "RMSE/MAE apply only to collaborative filtering since content-based doesn't predict a rating value."
    )
else:
    st.info("Click **Run Evaluation** to compute real metrics on this dataset (takes a few seconds).")
