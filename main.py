import pandas as pd
import numpy as np
from data_loader import load_data
from model import train_svd
from evaluation import calculate_rmse, precision_at_k
from visualization import plot_recommendations

# Load data
ratings, movies = load_data()

# Train model
predicted_ratings, movie_columns = train_svd(ratings)

predicted_df = pd.DataFrame(predicted_ratings, columns=movie_columns)

# RMSE
rmse = calculate_rmse(ratings, predicted_df)
print("RMSE:", round(rmse, 4))

# Precision
user_id = 1
k = 10
precision = precision_at_k(ratings, predicted_df, user_id, k)
print(f"Precision@{k}:", round(precision, 2))


# ===============================
# Get Top K Movies with Values
# ===============================

user_pred = predicted_df.iloc[user_id - 1].sort_values(ascending=False)

top_k_ids = user_pred.index[:k]
top_k_scores = user_pred.values[:k]

top_k_movies = movies[movies['movieId'].isin(top_k_ids)]
top_k_movies = top_k_movies.set_index('movieId').loc[top_k_ids]

# Add predicted rating column
top_k_movies['Predicted Rating'] = np.round(top_k_scores, 2)

# Add actual rating (if user rated)
actual_ratings = ratings[ratings.userId == user_id].set_index('movieId')['rating']

top_k_movies['Actual Rating'] = [
    actual_ratings.get(movie_id, "Not Rated")
    for movie_id in top_k_ids
]

print("\nTop 10 Recommended Movies with Predicted & Actual Ratings:\n")
print(top_k_movies[['title', 'genres', 'Predicted Rating', 'Actual Rating']])

# ===============================
# Plot Graph
# ===============================

movie_names = top_k_movies['title'].tolist()

plot_recommendations(movie_names, top_k_scores, precision, k)