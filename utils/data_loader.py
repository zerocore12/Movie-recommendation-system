"""
Shared data-loading helpers, cached so every page reuses the same
in-memory data and trained models instead of recomputing them.
"""

import streamlit as st
import pandas as pd
from utils.content_based import ContentBasedRecommender
from utils.collaborative import CollaborativeRecommender
from utils.hybrid import HybridRecommender

MOVIES_PATH = "data/movies.csv"
RATINGS_PATH = "data/ratings.csv"


@st.cache_data
def load_data():
    movies = pd.read_csv(MOVIES_PATH)
    ratings = pd.read_csv(RATINGS_PATH)
    return movies, ratings


@st.cache_resource
def load_models():
    movies, ratings = load_data()
    content_model = ContentBasedRecommender(movies)
    collab_model = CollaborativeRecommender(ratings, movies)
    hybrid_model = HybridRecommender(movies, ratings)
    return content_model, collab_model, hybrid_model
