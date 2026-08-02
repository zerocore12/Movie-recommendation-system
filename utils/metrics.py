"""
Evaluation Metrics
-------------------
Computes REAL evaluation numbers (not placeholders) by splitting ratings
into train/test, refitting the model on train, and measuring error /
ranking quality against the held-out test set.
"""

import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from utils.collaborative import CollaborativeRecommender
from utils.content_based import ContentBasedRecommender


def evaluate_collaborative(ratings_df: pd.DataFrame, movies_df: pd.DataFrame, k: int = 10, rating_threshold: float = 4.0):
    train, test = train_test_split(ratings_df, test_size=0.2, random_state=42)

    start = time.time()
    model = CollaborativeRecommender(train, movies_df)
    fit_time = time.time() - start

    # RMSE / MAE on test set
    errors = []
    for _, row in test.iterrows():
        if row["userId"] in model.predicted_df.index and row["movieId"] in model.predicted_df.columns:
            pred = model.predicted_df.loc[row["userId"], row["movieId"]]
            errors.append(pred - row["rating"])

    errors = np.array(errors)
    rmse = float(np.sqrt(np.mean(errors ** 2))) if len(errors) else None
    mae = float(np.mean(np.abs(errors))) if len(errors) else None

    # Precision@K / Recall@K
    precisions, recalls = [], []
    for user_id in test["userId"].unique():
        if user_id not in model.predicted_df.index:
            continue
        relevant = set(test[(test["userId"] == user_id) & (test["rating"] >= rating_threshold)]["movieId"])
        if not relevant:
            continue

        already_rated = train[train["userId"] == user_id]["movieId"].tolist()
        preds = model.predicted_df.loc[user_id].drop(labels=already_rated, errors="ignore")
        top_k = set(preds.sort_values(ascending=False).head(k).index)

        hits = len(top_k & relevant)
        precisions.append(hits / k)
        recalls.append(hits / len(relevant))

    return {
        "rmse": round(rmse, 3) if rmse else None,
        "mae": round(mae, 3) if mae else None,
        "precision_at_k": round(np.mean(precisions), 3) if precisions else None,
        "recall_at_k": round(np.mean(recalls), 3) if recalls else None,
        "fit_time_sec": round(fit_time, 3),
    }


def evaluate_content_based(ratings_df: pd.DataFrame, movies_df: pd.DataFrame, k: int = 10, rating_threshold: float = 4.0):
    train, test = train_test_split(ratings_df, test_size=0.2, random_state=42)

    start = time.time()
    model = ContentBasedRecommender(movies_df)
    fit_time = time.time() - start

    id_to_title = dict(zip(movies_df["movieId"], movies_df["title"]))

    precisions, recalls = [], []
    for user_id in test["userId"].unique():
        user_train = train[train["userId"] == user_id]
        if user_train.empty:
            continue
        seed_id = user_train.sort_values("rating", ascending=False).iloc[0]["movieId"]
        seed_title = id_to_title.get(seed_id)
        if seed_title is None:
            continue

        recs = model.recommend(seed_title, top_n=k)
        if recs.empty:
            continue

        relevant = set(test[(test["userId"] == user_id) & (test["rating"] >= rating_threshold)]["movieId"])
        if not relevant:
            continue

        hits = len(set(recs["movieId"]) & relevant)
        precisions.append(hits / k)
        recalls.append(hits / len(relevant))

    return {
        "rmse": None,
        "mae": None,
        "precision_at_k": round(np.mean(precisions), 3) if precisions else None,
        "recall_at_k": round(np.mean(recalls), 3) if recalls else None,
        "fit_time_sec": round(fit_time, 3),
    }
