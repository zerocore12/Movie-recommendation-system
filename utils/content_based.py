"""
Content-Based Filtering
------------------------
Recommends movies similar to a given movie using TF-IDF vectorization
of genre tags, ranked by cosine similarity.
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedRecommender:
    def __init__(self, movies_df: pd.DataFrame):
        self.movies = movies_df.reset_index(drop=True)
        self.movies["genre_text"] = self.movies["genres"].str.replace("|", " ", regex=False)
        self._build_similarity_matrix()

    def _build_similarity_matrix(self):
        tfidf = TfidfVectorizer(stop_words="english")
        tfidf_matrix = tfidf.fit_transform(self.movies["genre_text"])
        self.similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
        self.title_to_index = pd.Series(self.movies.index, index=self.movies["title"])

    def recommend(self, title: str, top_n: int = 10) -> pd.DataFrame:
        if title not in self.title_to_index:
            return pd.DataFrame()

        idx = self.title_to_index[title]
        scores = list(enumerate(self.similarity_matrix[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        scores = [s for s in scores if s[0] != idx][:top_n]

        indices = [i for i, _ in scores]
        sim_values = [round(s * 100, 1) for _, s in scores]

        result = self.movies.iloc[indices][["movieId", "title", "genres"]].copy()
        result["similarity"] = sim_values
        return result.reset_index(drop=True)
