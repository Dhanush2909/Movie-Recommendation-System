import numpy as np
from scipy.sparse.linalg import svds

def train_svd(ratings, k=50):
    user_item_matrix = ratings.pivot(
        index='userId',
        columns='movieId',
        values='rating'
    ).fillna(0)

    matrix = user_item_matrix.values

    user_mean = np.mean(matrix, axis=1)
    matrix_norm = matrix - user_mean.reshape(-1, 1)

    U, sigma, Vt = svds(matrix_norm, k=k)
    sigma = np.diag(sigma)

    predicted_ratings = np.dot(np.dot(U, sigma), Vt) + user_mean.reshape(-1, 1)

    return predicted_ratings, user_item_matrix.columns