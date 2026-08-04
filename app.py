import streamlit as st
from utils.data_loader import load_data

st.set_page_config(page_title="AI Movie Recommender", page_icon="🎬", layout="wide")

st.markdown(
    """
    <style>
    .kpi-card {
        background-color: #1A1D24;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        border: 1px solid #2A2E37;
    }
    .kpi-number { font-size: 32px; font-weight: 700; color: #E50914; }
    .kpi-label { font-size: 14px; color: #AAAAAA; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🎬 AI Movie Recommendation System")
st.caption("Content-Based · Collaborative Filtering · Hybrid Recommendation")

movies, ratings = load_data()

col1, col2, col3, col4 = st.columns(4)
kpis = [
    (col1, "Movies", f"{movies['movieId'].nunique():,}"),
    (col2, "Users", f"{ratings['userId'].nunique():,}"),
    (col3, "Ratings", f"{len(ratings):,}"),
    (col4, "Genres", f"{movies['genres'].str.split('|').explode().nunique():,}"),
]
for col, label, value in kpis:
    with col:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-number">{value}</div>'
            f'<div class="kpi-label">{label}</div></div>',
            unsafe_allow_html=True,
        )

st.markdown("---")

st.subheader("How it works")
left, right = st.columns(2)

with left:
    st.markdown("**Content-Based Pipeline**")
    st.code(
        "Movie Dataset\n  -> Cleaning\n  -> Genre Feature Engineering\n"
        "  -> TF-IDF Vectorization\n  -> Cosine Similarity\n  -> Top-K Movies",
        language=None,
    )

with right:
    st.markdown("**Collaborative Pipeline**")
    st.code(
        "Ratings Dataset\n  -> User-Movie Matrix\n  -> SVD Matrix Factorization\n"
        "  -> Predicted Ratings\n  -> Top-K Recommendations",
        language=None,
    )

st.markdown("**Hybrid Score**")
st.latex(r"\text{Final Score} = 0.6 \times \text{Content Score} + 0.4 \times \text{Collaborative Score}")

st.markdown("---")
st.info("Use the sidebar to navigate: **Recommendation**, **Analytics**, **Model Comparison**, and **About Model**.")

st.caption("Dataset: MovieLens (real ratings, trimmed to top 300 movies / 300 users for performance). See README for full-scale swap-in instructions.")
