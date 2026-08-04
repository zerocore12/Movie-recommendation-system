import streamlit as st
import pandas as pd
import plotly.express as px
from utils.data_loader import load_data

st.set_page_config(page_title="Analytics", page_icon="📊", layout="wide")
st.title("📊 Analytics Dashboard")

movies, ratings = load_data()

col1, col2 = st.columns(2)

# ---------------- Genre distribution ----------------
with col1:
    st.subheader("Genre Distribution")
    genre_counts = movies["genres"].str.split("|").explode().value_counts().reset_index()
    genre_counts.columns = ["genre", "count"]
    fig = px.bar(genre_counts, x="genre", y="count", color="count", color_continuous_scale="Reds")
    st.plotly_chart(fig, use_container_width=True)

# ---------------- Ratings distribution ----------------
with col2:
    st.subheader("Ratings Distribution")
    fig = px.histogram(ratings, x="rating", nbins=10, color_discrete_sequence=["#E50914"])
    st.plotly_chart(fig, use_container_width=True)

col3, col4 = st.columns(2)

# ---------------- Top rated movies (min 20 ratings) ----------------
with col3:
    st.subheader("Top Rated Movies")
    agg = ratings.groupby("movieId")["rating"].agg(["mean", "count"])
    agg = agg[agg["count"] >= 20].sort_values("mean", ascending=False).head(10)
    agg = agg.merge(movies[["movieId", "title"]], on="movieId")
    fig = px.bar(agg, x="mean", y="title", orientation="h", color="mean", color_continuous_scale="Reds")
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

# ---------------- Most rated movies ----------------
with col4:
    st.subheader("Most Rated Movies")
    counts = ratings["movieId"].value_counts().head(10).reset_index()
    counts.columns = ["movieId", "count"]
    counts = counts.merge(movies[["movieId", "title"]], on="movieId")
    fig = px.bar(counts, x="count", y="title", orientation="h", color="count", color_continuous_scale="Reds")
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.subheader("Average Rating by Genre (Heatmap-style)")
exploded = movies[["movieId", "genres"]].copy()
exploded["genres"] = exploded["genres"].str.split("|")
exploded = exploded.explode("genres")
merged = exploded.merge(ratings, on="movieId")
genre_avg = merged.groupby("genres")["rating"].mean().sort_values(ascending=False).reset_index()
fig = px.imshow(
    [genre_avg["rating"].tolist()],
    labels=dict(x="Genre", color="Avg Rating"),
    x=genre_avg["genres"].tolist(),
    color_continuous_scale="Reds",
    aspect="auto",
)
st.plotly_chart(fig, use_container_width=True)
