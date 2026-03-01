import matplotlib.pyplot as plt

def plot_recommendations(movie_names, scores, precision, k):
    plt.figure(figsize=(12,6))
    plt.bar(movie_names, scores)
    plt.xticks(rotation=90)
    plt.title(f"Top {k} Recommended Movies\nPrecision@{k} = {precision:.2f}")
    plt.xlabel("Movie Titles")
    plt.ylabel("Predicted Rating")
    plt.tight_layout()
    plt.show()