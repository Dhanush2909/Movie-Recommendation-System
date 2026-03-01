from sklearn.metrics import mean_squared_error
from math import sqrt

def calculate_rmse(ratings, predicted_df):
    actual = []
    predicted = []

    for row in ratings.itertuples():
        actual.append(row.rating)
        predicted.append(predicted_df.iloc[row.userId - 1][row.movieId])

    rmse = sqrt(mean_squared_error(actual, predicted))
    return rmse


def precision_at_k(ratings, predicted_df, user_id=1, k=10, threshold=4.0):
    user_actual = ratings[ratings.userId == user_id]
    relevant_movies = user_actual[user_actual.rating >= threshold].movieId.tolist()

    user_pred = predicted_df.iloc[user_id - 1].sort_values(ascending=False)

    top_k_ids = user_pred.index[:k]

    relevance = [1 if movie in relevant_movies else 0 for movie in top_k_ids]

    return sum(relevance) / k