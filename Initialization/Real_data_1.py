import argparse
import json
from pathlib import Path
import re
import zipfile

import numpy as np


def sample_netflix(archive_path, output_path, num_users, num_movies, seed):
    rng = np.random.default_rng(seed)

    with zipfile.ZipFile(archive_path) as archive:
        files = sorted(
            name for name in archive.namelist()
            if re.fullmatch(r"combined_data_[1-4]\.txt", Path(name).name)
        )
        if len(files) != 4:
            raise ValueError("The archive must contain all four combined_data files.")

        # Collect actual IDs. Netflix user IDs have gaps, so sampling integers
        # between the smallest and largest user ID would select nonexistent users.
        all_users = set()
        all_movies = set()
        source_rating_count = 0
        for name in files:
            print(f"Finding user and movie IDs in {name}", flush=True)
            with archive.open(name) as source:
                for line in source:
                    if line.rstrip().endswith(b":"):
                        all_movies.add(int(line.rstrip()[:-1]))
                    else:
                        all_users.add(int(line.split(b",", 1)[0]))
                        source_rating_count += 1

        if (len(all_users), len(all_movies), source_rating_count) != (
            480189, 17770, 100480507
        ):
            raise ValueError("Source counts do not match the complete Netflix Prize dataset.")
        if not 1 <= num_users <= len(all_users):
            raise ValueError("Requested user count is outside the source dataset range.")
        if not 1 <= num_movies <= len(all_movies):
            raise ValueError("Requested movie count is outside the source dataset range.")

        # Sample rows and columns independently, uniformly, without replacement.
        # Sorting afterward only determines their order in the saved matrix.
        user_ids = np.sort(rng.choice(sorted(all_users), num_users, replace=False))
        movie_ids = np.sort(rng.choice(sorted(all_movies), num_movies, replace=False))
        user_rows = {int(user): row for row, user in enumerate(user_ids)}
        movie_columns = {int(movie): column for column, movie in enumerate(movie_ids)}
        ratings = np.full((num_users, num_movies), np.nan)
        original_user_counts = np.zeros(num_users, dtype=np.int64)

        for name in files:
            print(f"Extracting sampled ratings from {name}", flush=True)
            with archive.open(name) as source:
                column = None
                for line in source:
                    if line.rstrip().endswith(b":"):
                        column = movie_columns.get(int(line.rstrip()[:-1]))
                        continue
                    user_text, rating_text, date_text = line.rstrip().split(b",")
                    row = user_rows.get(int(user_text))
                    if row is None:
                        continue
                    original_user_counts[row] += 1
                    if column is None:
                        continue
                    rating = int(rating_text)
                    if not 1 <= rating <= 5:
                        raise ValueError("Source rating is outside the 1–5 scale.")
                    if not np.isnan(ratings[row, column]):
                        raise ValueError("Duplicate user–movie rating in the source.")
                    ratings[row, column] = rating

    observed = ~np.isnan(ratings)
    user_counts = observed.sum(axis=1)
    movie_counts = observed.sum(axis=0)
    metadata = {
        "source": "https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data",
        "source_files": files,
        "source_users": len(all_users),
        "source_movies": len(all_movies),
        "source_ratings": source_rating_count,
        "seed": seed,
        "sampling": "Independent uniform user and movie samples without replacement",
        "shape": list(ratings.shape),
        "observed_ratings": int(observed.sum()),
        "density": float(observed.mean()),
        "users_with_zero_ratings": int((user_counts == 0).sum()),
        "movies_with_zero_ratings": int((movie_counts == 0).sum()),
        "users_with_at_least_15_ratings": int((user_counts >= 15).sum()),
        "ratings_per_user_min_median_max": [
            int(user_counts.min()), float(np.median(user_counts)), int(user_counts.max())
        ],
        "star_counts": {str(star): int((ratings == star).sum()) for star in range(1, 6)},
        "missing_value": "NaN",
    }

    # user_ids[row] and movie_ids[column] map matrix positions to Netflix IDs.
    # All observed ratings are retained here. Split training and test data later.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".npz.tmp")
    with temporary_path.open("wb") as output:
        np.savez_compressed(
            output,
            ratings=ratings,
            user_ids=user_ids,
            movie_ids=movie_ids,
            original_user_rating_counts=original_user_counts,
            metadata=np.array(json.dumps(metadata)),
        )
    temporary_path.replace(output_path)
    print(json.dumps(metadata, indent=2), flush=True)
    print(f"Saved {output_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sample a matrix from the complete Netflix Prize ratings archive."
    )
    parser.add_argument("archive", type=Path, help="Path to the Kaggle dataset ZIP")
    parser.add_argument("--users", type=int, default=1000)
    parser.add_argument("--movies", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parent / "netflix_sample_1000x2000.npz",
    )
    args = parser.parse_args()
    sample_netflix(args.archive, args.output, args.users, args.movies, args.seed)
