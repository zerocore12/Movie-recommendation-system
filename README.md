# Movie Recommendation System

This is a project I built to actually understand how recommendation systems work — not just in theory, but by building one from scratch. It uses real MovieLens rating data and gives movie suggestions in three different ways: content-based, collaborative filtering, and a hybrid of both.

I wanted this to go beyond "train one model and print results," so it's built as a proper multi-page Streamlit app with an actual UI, live evaluation metrics, and analytics.

## What it does

- Recommends movies three ways:
  - **Content-based** — finds movies similar to one you picked, using TF-IDF and cosine similarity on genres
  - **Collaborative filtering** — uses SVD to find patterns in how users rate movies, and predicts what you'd rate something you haven't seen
  - **Hybrid** — combines both (60% content, 40% collaborative) for a blended recommendation
- Shows *why* a movie was recommended, not just the recommendation itself
- Has a Model Comparison page that actually computes Precision@K, Recall@K, RMSE, and MAE live — these aren't hardcoded, they get recalculated every time you hit "Run Evaluation"
- Analytics page with genre distribution, top-rated movies, etc.
- Optional poster fetching through the TMDB API
- Export any recommendation list as a CSV

## Dataset

I used a trimmed version of the MovieLens dataset — kept it to the 300 most-rated movies and 300 most-active users (~65,700 ratings) so the app doesn't take forever to load. Real data, just a smaller slice of it.

## Why three different approaches

Honestly, this was the most useful part of building it. Content-based and collaborative filtering fail in different situations — content-based can't tell you *why* people liked something beyond genre tags, and collaborative filtering falls apart for new users/movies with no rating history (the "cold start" problem). Building the hybrid model made that tradeoff click in a way just reading about it never did.

## Project structure
movie-recommendation-system/
├── app.py # Home page
├── requirements.txt
├── data/
│ ├── movies.csv
│ └── ratings.csv
├── utils/
│ ├── content_based.py
│ ├── collaborative.py
│ ├── hybrid.py
│ ├── metrics.py # evaluation logic
│ ├── poster.py # TMDB integration
│ └── data_loader.py
└── pages/
├── 1_Recommendation.py
├── 2_Analytics.py
├── 3_Model_Comparison.py
└── 4_About_Model.py

## Running it locally

```bash
git clone <this-repo-url>
cd movie-recommendation-system
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
streamlit run app.py
```

If you want real posters instead of placeholders, grab a free API key from [TMDB](https://www.themoviedb.org/settings/api) and set it as an environment variable:

```bash
$env:TMDB_API_KEY="your_key_here"
```

Skip this if you don't care about posters — the app still works fine without it.

## How the metrics actually work

- **Precision@K** — of the top-K recommendations, how many did the user actually rate 4+ stars in the test set?
- **Recall@K** — of everything the user rated 4+ stars, how many showed up in the top-K?
- **RMSE/MAE** — only applies to collaborative filtering, since that's the only one predicting an actual rating value

All computed through an 80/20 train-test split, live on the Model Comparison page.

## Things I'd improve if I kept working on this

- Swap in the full-size MovieLens dataset instead of the trimmed one
- Switch to the `surprise` library's SVD implementation — mine fills missing ratings with 0, which quietly biases the RMSE upward. Works fine for a demo, not something I'd ship as-is
- Add real content features (plot, cast, director) instead of just genres
- Save trained models to disk instead of retraining every time the app restarts
- Deploy it somewhere so it's not just a local demo

## Built with

Python, Streamlit, pandas, scikit-learn, Plotly, TMDB API

— Narayan