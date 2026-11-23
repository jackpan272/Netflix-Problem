import numpy as np

rng = np.random.default_rng(11)

# Movie genres are the indices 0 through 5.
genres = ["sci-fi", "horror", "sci-fi", "comedy", "horror", "comedy"]
preferences = {"sci-fi": 5, "horror": 2, "comedy": 3}


ratings = np.full((5, len(genres)), np.nan)

for user_id in range(5):
    movie_ids = rng.choice(len(genres), size=3, replace=False)
    for movie_id in movie_ids:
        ratings[user_id, movie_id] = preferences[genres[movie_id]]

print(ratings)