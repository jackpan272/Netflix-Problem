import argparse
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np


def find_eligible_users(archive, files, movie_ids, expected_ratings, expected_movies):
    """Find all users with at least one rating among the initial movie columns."""
    selected_movies = set(movie_ids.tolist())
    eligible_users = set()
    source_movies = set()
    source_ratings = 0
    for name in files:
        print(f"Finding eligible replacement users in {name}...", flush=True)
        with archive.open(name) as raw_source:
            with io.BufferedReader(raw_source) as source:
                selected = False
                for line in source:
                    line = line.rstrip()
                    if line.endswith(b":"):
                        movie_id = int(line[:-1])
                        source_movies.add(movie_id)
                        selected = movie_id in selected_movies
                    else:
                        source_ratings += 1
                        if selected:
                            eligible_users.add(int(line.split(b",", 1)[0]))
    if source_ratings != expected_ratings or len(source_movies) != expected_movies:
        raise ValueError("Archive counts do not match the original sample's source.")
    return eligible_users


def read_user_histories(archive, files, user_ids):
    """Keep complete rating histories only for the final selected users."""
    histories = {int(user): {} for user in user_ids}
    for name in files:
        print(f"Reading final users' ratings from {name}...", flush=True)
        with archive.open(name) as raw_source:
            with io.BufferedReader(raw_source) as source:
                movie_id = None
                for line in source:
                    line = line.rstrip()
                    if line.endswith(b":"):
                        movie_id = int(line[:-1])
                        continue
                    user_text, rating_text, date_text = line.split(b",")
                    history = histories.get(int(user_text))
                    if history is not None:
                        rating = int(rating_text)
                        if not 1 <= rating <= 5 or movie_id in history:
                            raise ValueError("Invalid or duplicate source rating.")
                        history[movie_id] = rating
    return histories


def replace_empty_rows_and_columns(archive_path, input_path, output_path, seed):
    rng = np.random.default_rng(seed)
    with np.load(input_path) as data:
        initial_ratings = data["ratings"]
        initial_users = data["user_ids"]
        initial_movies = data["movie_ids"]
        initial_counts = data["original_user_rating_counts"]
        source_metadata = json.loads(str(data["metadata"]))

    if initial_ratings.shape != (len(initial_users), len(initial_movies)):
        raise ValueError("Input matrix dimensions do not match the saved IDs.")
    if (len(np.unique(initial_users)) != len(initial_users)
            or len(np.unique(initial_movies)) != len(initial_movies)):
        raise ValueError("Input user and movie IDs must be distinct.")
    observed = ~np.isnan(initial_ratings)
    empty_rows = np.flatnonzero(observed.sum(axis=1) == 0)
    final_users = initial_users.copy()
    final_movies = initial_movies.copy()

    with zipfile.ZipFile(archive_path) as archive:
        files = sorted(
            name for name in archive.namelist()
            if re.fullmatch(r"combined_data_[1-4]\.txt", Path(name).name)
        )
        if len(files) != 4:
            raise ValueError("Expected all four Netflix combined_data files.")

        # Every eligible USER has equal selection probability, regardless of
        # how many ratings they have. Exclude all initially selected users.
        eligible_users = find_eligible_users(
            archive, files, initial_movies,
            source_metadata["source_ratings"], source_metadata["source_movies"],
        )
        candidates = np.array(sorted(eligible_users - set(initial_users.tolist())))
        if len(candidates) < len(empty_rows):
            raise ValueError("There are too few eligible users to replace every empty row.")
        replacement_users = rng.choice(candidates, size=len(empty_rows), replace=False)
        final_users[empty_rows] = replacement_users
        histories = read_user_histories(archive, files, final_users)

    # Rebuild rows for the initial movies before deciding which columns are empty.
    # Replacement users can supply ratings for previously empty movie columns.
    ratings = np.full(initial_ratings.shape, np.nan)
    initial_columns = {int(movie): column for column, movie in enumerate(initial_movies)}
    for row, user in enumerate(final_users):
        for movie, rating in histories[int(user)].items():
            column = initial_columns.get(movie)
            if column is not None:
                ratings[row, column] = rating
    empty_columns = np.flatnonzero(np.all(np.isnan(ratings), axis=0))

    # Every eligible MOVIE has equal selection probability. Exclude every
    # initially selected movie and require a rating from a final selected user.
    eligible_movies = set()
    for history in histories.values():
        eligible_movies.update(history)
    candidates = np.array(sorted(eligible_movies - set(initial_movies.tolist())))
    if len(candidates) < len(empty_columns):
        raise ValueError("There are too few eligible movies to replace every empty column.")
    replacement_movies = rng.choice(candidates, size=len(empty_columns), replace=False)
    final_movies[empty_columns] = replacement_movies
    final_columns = {int(movie): column for column, movie in enumerate(final_movies)}
    for row, user in enumerate(final_users):
        for movie, rating in histories[int(user)].items():
            column = final_columns.get(movie)
            if column is not None:
                ratings[row, column] = rating

    original_counts = np.array([len(histories[int(user)]) for user in final_users])
    retained_rows = np.flatnonzero(observed.any(axis=1))
    if not np.array_equal(original_counts[retained_rows], initial_counts[retained_rows]):
        raise ValueError("Retained users' original counts do not match the input sample.")
    if not np.array_equal(ratings[observed], initial_ratings[observed]):
        raise ValueError("An observed input rating was lost or changed.")
    final_observed = ~np.isnan(ratings)
    user_counts = final_observed.sum(axis=1)
    movie_counts = final_observed.sum(axis=0)
    if np.any(user_counts == 0) or np.any(movie_counts == 0):
        raise ValueError("An empty row or column remains after replacement.")

    metadata = {
        "source": source_metadata["source"],
        "source_files": files,
        "source_users": source_metadata["source_users"],
        "source_movies": source_metadata["source_movies"],
        "source_ratings": source_metadata["source_ratings"],
        "input_sample": input_path.name,
        "initial_sampling_seed": source_metadata["seed"],
        "seed": seed,
        "sampling": (
            "Start with iteration 1. Replace empty rows uniformly among unselected "
            "users rating at least one initial movie, without replacement. Then "
            "replace empty columns uniformly among unselected movies rated by "
            "at least one final user, without replacement."
        ),
        "users_replaced": int(len(empty_rows)),
        "movies_replaced": int(len(empty_columns)),
        "shape": list(ratings.shape),
        "observed_ratings": int(final_observed.sum()),
        "density": float(final_observed.mean()),
        "users_with_zero_ratings": int((user_counts == 0).sum()),
        "movies_with_zero_ratings": int((movie_counts == 0).sum()),
        "users_with_at_least_15_ratings": int((user_counts >= 15).sum()),
        "ratings_per_user_min_median_max": [
            int(user_counts.min()), float(np.median(user_counts)), int(user_counts.max())
        ],
        "star_counts": {str(star): int((ratings == star).sum()) for star in range(1, 6)},
        "missing_value": "NaN",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".npz.tmp")
    with temporary_path.open("wb") as output:
        np.savez_compressed(
            output, ratings=ratings, user_ids=final_users, movie_ids=final_movies,
            original_user_rating_counts=original_counts,
            replaced_user_ids=initial_users[empty_rows], replacement_user_ids=replacement_users,
            replaced_movie_ids=initial_movies[empty_columns], replacement_movie_ids=replacement_movies,
            metadata=np.array(json.dumps(metadata)),
        )
    temporary_path.replace(output_path)
    print(json.dumps(metadata, indent=2), flush=True)
    print(f"Saved {output_path}", flush=True)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Replace empty users, then empty movies, in iteration 1.")
    parser.add_argument("--archive", type=Path, default=Path("/private/tmp/math514-netflix-prize.zip"))
    parser.add_argument("--input", type=Path, default=folder / "netflix_sample_1000x2000.npz")
    parser.add_argument("--output", type=Path, default=folder / "netflix_sample_1000x2000_2.npz")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose a separate output file for iteration 2.")
    replace_empty_rows_and_columns(args.archive, args.input, args.output, args.seed)
