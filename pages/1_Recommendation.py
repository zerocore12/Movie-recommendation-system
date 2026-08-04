import streamlit as st
import pandas as pd
from utils.data_loader import load_data, load_models
from utils.poster import get_poster_url

st.set_page_config(page_title="Recommendation", page_icon="🎬", layout="wide")
st.title("🎬 Recommend Movies")

movies, ratings = load_data()
content_model, collab_model, hybrid_model = load_models()

# ---------------- Sidebar ----------------
st.sidebar.header("Recommendation Method")
method = st.sidebar.radio("Choose a method", ["Content-Based", "Collaborative", "Hybrid"])

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset**")
st.sidebar.write(f"Movies: {movies['movieId'].nunique()}")
st.sidebar.write(f"Users: {ratings['userId'].nunique()}")
st.sidebar.write(f"Ratings: {len(ratings)}")

st.sidebar.markdown("---")
st.sidebar.markdown("**Model Used**")
model_info = {
    "Content-Based": "TF-IDF + Cosine Similarity",
    "Collaborative": "SVD Matrix Factorization",
    "Hybrid": "Weighted Hybrid (0.6 Content + 0.4 Collaborative)",
}
st.sidebar.write(model_info[method])

top_n = st.slider("Number of recommendations", 1, 20, 10)

results = None
seed_label = None

# ---------------- Content-Based ----------------
if method == "Content-Based":
    title = st.selectbox("🔍 Search Movie", sorted(movies["title"].tolist()))
    if st.button("🎬 Recommend Movies", type="primary"):
        with st.spinner("Finding Similar Movies..."):
            results = content_model.recommend(title, top_n=top_n)
        seed_label = title

# ---------------- Collaborative ----------------
elif method == "Collaborative":
    user_id = st.selectbox("Select User ID", sorted(ratings["userId"].unique().tolist()))
    if st.button("🎬 Recommend Movies", type="primary"):
        with st.spinner("Finding Similar Movies..."):
            results = collab_model.recommend(user_id, top_n=top_n)
        seed_label = f"User {user_id}'s taste profile"

# ---------------- Hybrid ----------------
else:
    user_id = st.selectbox("Select User ID", sorted(ratings["userId"].unique().tolist()))
    if st.button("🎬 Recommend Movies", type="primary"):
        with st.spinner("Finding Similar Movies..."):
            results = hybrid_model.recommend(user_id, top_n=top_n)
        if not results.empty:
            seed_label = f"Because you rated \"{results.iloc[0]['seed_movie']}\" highly"

# ---------------- Display ----------------
if results is not None:
    if results.empty:
        st.warning("No recommendations found — try a different movie or user.")
    else:
        st.success(seed_label)
        st.markdown("### Recommended Movies")

        cols = st.columns(5)
        for i, (_, row) in enumerate(results.iterrows()):
            with cols[i % 5]:
                st.image(get_poster_url(row["title"]), use_container_width=True)
                st.markdown(f"**{row['title']}**")
                st.caption(row["genres"].replace("|", " · "))

                if method == "Content-Based":
                    st.progress(row["similarity"] / 100)
                    st.caption(f"Similarity: {row['similarity']}%")
                    with st.expander("Why this movie?"):
                        st.write("✔ Similar genre profile")
                        st.write("✔ High keyword/genre overlap")
                        st.write(f"✔ Cosine similarity: **{row['similarity']}%**")

                elif method == "Collaborative":
                    st.caption(f"Predicted Rating: ⭐ {row['predicted_rating']}")
                    with st.expander("Why this movie?"):
                        st.write("✔ Users with similar taste rated this highly")
                        st.write(f"✔ Predicted rating: **{row['predicted_rating']} / 5**")

                else:
                    st.progress(min(row["final_score"], 100) / 100)
                    st.caption(f"Match Score: {row['final_score']}%")
                    with st.expander("Why this movie?"):
                        explanation = hybrid_model.explain(row)
                        st.write(f"✔ Genre similarity: **{explanation['genre_similarity']}%**")
                        st.write(f"✔ Collaborative score: **{explanation['collaborative_score']}%**")
                        st.write(f"✔ Final weighted score: **{explanation['final_score']}%**")
                        st.write(f"✔ Based on: *{explanation['based_on']}*")

        st.markdown("---")
        csv = results.to_csv(index=False).encode("utf-8")
        st.download_button("⬇ Download Recommendations (CSV)", csv, "recommendations.csv", "text/csv")

st.caption("Posters load via TMDB API if TMDB_API_KEY is set as an environment variable — otherwise placeholders are shown. See README.")
