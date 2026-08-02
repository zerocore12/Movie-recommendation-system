"""
Hybrid Recommender
-------------------
Combines content-based similarity and collaborative predicted rating
into a single weighted score:  final = 0.6 * content_score + 0.4 * collab_score
Also generates human-readable "why recommended" explanations.
"""

import pandas as pd
from utils.content_based import ContentBasedRecommender
from utils.collaborative import CollaborativeRecommender

CONTENT_WEIGHT = 0.6
COLLAB_WEIGHT = 0.4


class HybridRecommender:
    def __init__(self, movies_df: pd.DataFrame, ratings_df: pd.DataFrame):
        self.movies = movies_df
        self.ratings = ratings_df
        self.content_model = ContentBasedRecommender(movies_df)
        self.collab_model = CollaborativeRecommender(ratings_df, movies_df)

    def recommend(self, user_id: int, top_n: int = 10) -> pd.DataFrame:
        user_ratings = self.ratings[self.ratings["userId"] == user_id]
        if user_ratings.empty:
            return pd.DataFrame()

        seed_movie_id = user_ratings.sort_values("rating", ascending=False).iloc[0]["movieId"]
        seed_title = self.movies.loc[self.movies["movieId"] == seed_movie_id, "title"].values[0]

        content_recs = self.content_model.recommend(seed_title, top_n=top_n * 3)
        if content_recs.empty or user_id not in self.collab_model.predicted_df.index:
            return pd.DataFrame()

        candidate_ids = content_recs["movieId"]
        collab_scores = self.collab_model.predicted_df.loc[user_id, candidate_ids]

        merged = content_recs.set_index("movieId")
        merged["collab_score"] = collab_scores
        merged["collab_score_norm"] = (
            (merged["collab_score"] - merged["collab_score"].min())
            / (merged["collab_score"].max() - merged["collab_score"].min() + 1e-9)
            * 100
        )
        merged["final_score"] = (
            CONTENT_WEIGHT * merged["similarity"] + COLLAB_WEIGHT * merged["collab_score_norm"]
        ).round(1)

        merged = merged.sort_values("final_score", ascending=False).head(top_n)
        merged["seed_movie"] = seed_title
        return merged.reset_index()[
            ["movieId", "title", "genres", "similarity", "collab_score_norm", "final_score", "seed_movie"]
        ]

    def explain(self, row: pd.Series) -> dict:
        """Returns a breakdown dict for the explainability card."""
        return {
            "genre_similarity": round(row["similarity"], 1),
            "collaborative_score": round(row["collab_score_norm"], 1),
            "final_score": round(row["final_score"], 1),
            "based_on": row["seed_movie"],
        }
