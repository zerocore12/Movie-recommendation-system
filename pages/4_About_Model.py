import streamlit as st

st.set_page_config(page_title="About Model", page_icon="🧠", layout="wide")
st.title("🧠 About the Models")

st.markdown("""
This app uses three recommendation strategies. Each answers a different
question about "what should this person watch next?"
""")

st.markdown("---")

st.subheader("1. Content-Based Filtering")
st.markdown("""
**Question it answers:** *"What else is similar to the movie you liked?"*

**Uses:**
- Genres
- (Extendable to: overview text, keywords, cast, director — see Future Improvements in README)

**How it works:**
1. Every movie's genres are converted into a numeric vector using **TF-IDF**
   (Term Frequency–Inverse Document Frequency) — this weighs genres by how
   distinctive they are, not just how common.
2. **Cosine similarity** measures the angle between two movies' vectors —
   a smaller angle means more similar taste profiles.
3. The top-N most similar movies are returned.

**Strength:** Works even for brand-new movies with no ratings yet (no "cold start" problem).
**Weakness:** Can't capture *why* people actually enjoyed a movie beyond its genre tags.
""")

st.markdown("---")

st.subheader("2. Collaborative Filtering")
st.markdown("""
**Question it answers:** *"What did people with similar taste to you enjoy?"*

**Uses:**
- User ratings only (no metadata about the movie itself)
- **Latent factors** — hidden patterns in taste (e.g., "prefers dark, slow-paced dramas")
  that aren't explicitly labeled anywhere but emerge from the ratings data.

**How it works:**
1. Build a **user × movie matrix** of ratings.
2. Apply **SVD (Singular Value Decomposition)** — a matrix factorization
   technique that compresses this large sparse matrix into a small set of
   latent factors per user and per movie.
3. Multiply the factors back together to predict ratings for movies the
   user hasn't seen yet.
4. Recommend the highest predicted ratings.

**Strength:** Captures subtle taste patterns humans wouldn't think to tag manually.
**Weakness:** Struggles with brand-new users or movies with few ratings ("cold start").
""")

st.markdown("---")

st.subheader("3. Hybrid Recommendation")
st.markdown("""
**Question it answers:** *"What balances both your taste profile AND what similar users liked?"*

**Formula:**
""")
st.latex(r"\text{Final Score} = 0.6 \times \text{Content Score} + 0.4 \times \text{Collaborative Score}")
st.markdown("""
The weights (0.6 / 0.4) favor content similarity slightly, since it's more
stable with smaller datasets — but they're easy to tune in `utils/hybrid.py`.

**Strength:** Covers both algorithms' blind spots — new movies (content) and deep taste patterns (collaborative).
""")

st.markdown("---")
st.caption("See the Model Comparison page for how these actually perform on real held-out data.")
