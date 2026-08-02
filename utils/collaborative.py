"""
Collaborative Filtering
------------------------
Learns latent taste patterns from the user-movie ratings matrix using
Truncated SVD (matrix factorization), then predicts ratings for movies
a user hasn't seen yet.
"""

import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD


class CollaborativeRecommender:
    def __init__(self, ratings_df: pd.DataFrame, movies_df: pd.DataFrame, n_factors: int = 20):
        self.ratings = ratings_df
        self.movies = movies_df
        self.n_factors = n_factors
        self._build_model()

    def _build_model(self):
        self.user_item_matrix = self.ratings.pivot_table(
            index="userId", columns="movieId", values="rating"
        ).fillna(0)

        n_components = min(self.n_factors, min(self.user_item_matrix.shape) - 1)
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        latent_matrix = svd.fit_transform(self.user_item_matrix)
        predicted = np.dot(latent_matrix, svd.components_)

        self.predicted_df = pd.DataFrame(
            predicted,
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.columns,
        )

    def recommend(self, user_id: int, top_n: int = 10) -> pd.DataFrame:
        if user_id not in self.predicted_df.index:
            return pd.DataFrame()

        already_rated = self.ratings[self.ratings["userId"] == user_id]["movieId"].tolist()
        predictions = self.predicted_df.loc[user_id].drop(labels=already_rated, errors="ignore")
        top = predictions.sort_values(ascending=False).head(top_n)

        result = self.movies[self.movies["movieId"].isin(top.index)][["movieId", "title", "genres"]].copy()
        result["predicted_rating"] = result["movieId"].map(top).round(2)
        return result.sort_values("predicted_rating", ascending=False).reset_index(drop=True)
