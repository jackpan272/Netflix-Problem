import argparse
import json
from pathlib import Path

import numpy as np

from view_data_1 import (
    compare_user_overlap,
    original_distribution,
    print_comparison,
    summarize_distribution,
)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Analyze iteration 2 alongside original Netflix data.")
    parser.add_argument("--archive", type=Path, default=Path("/private/tmp/math514-netflix-prize.zip"))
    args = parser.parse_args()
    file_path = folder / "netflix_sample_1000x2000_2.npz"

    with np.load(file_path) as data:
        print("Arrays in the file:", data.files)
        ratings = data["ratings"]
        user_ids = data["user_ids"]
        original_user_counts = data["original_user_rating_counts"]
        metadata = json.loads(str(data["metadata"]))

    print("Matrix dimensions:", ratings.shape)
    print("Replaced users:", metadata["users_replaced"])
    print("Replaced movies:", metadata["movies_replaced"])
    print("Sampling rule:", metadata["sampling"])
    print("Full ratings matrix:")
    np.set_printoptions(threshold=np.inf)
    print(ratings)
    np.savetxt(file_path.with_suffix(".csv"), ratings, delimiter=",")

    observed = ~np.isnan(ratings)
    sample = summarize_distribution(
        observed.sum(axis=1), observed.sum(axis=0),
        [np.count_nonzero(ratings == stars) for stars in range(1, 6)],
    )
    original = original_distribution(args.archive, folder / "netflix_original_distribution.json")
    if (original["users"], original["movies"], original["ratings"]) != (
        metadata["source_users"], metadata["source_movies"], metadata["source_ratings"]
    ):
        raise ValueError("Original statistics do not match this sample's source dataset.")
    print_comparison(original, sample)
    compare_user_overlap(
        ratings, user_ids, original_user_counts, args.archive,
        folder / "netflix_user_overlap_2.npz",
    )
