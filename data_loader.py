import pandas as pd

def load_data():
    ratings = pd.read_csv("rating.csv", nrows=1000000)
    movies = pd.read_csv("movie.csv")
    return ratings, movies