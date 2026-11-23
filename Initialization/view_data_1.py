import argparse
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np


def summarize_distribution(user_counts, movie_counts, star_counts):
    total = int(user_counts.sum())
    return {
        "users": int(user_counts.size),
        "movies": int(movie_counts.size),
        "ratings": total,
        "density_percent": 100 * total / (user_counts.size * movie_counts.size),
        "empty_users": int(np.count_nonzero(user_counts == 0)),
        "empty_movies": int(np.count_nonzero(movie_counts == 0)),
        "users_with_at_least_15": int(np.count_nonzero(user_counts >= 15)),
        "user_percentiles": np.percentile(user_counts, [0, 25, 50, 75, 100]).tolist(),
        "movie_percentiles": np.percentile(movie_counts, [0, 25, 50, 75, 100]).tolist(),
        "user_mean": float(user_counts.mean()),
        "movie_mean": float(movie_counts.mean()),
        "star_counts": [int(count) for count in star_counts],
    }


def original_distribution(archive_path, cache_path):
    if cache_path.exists():
        with cache_path.open() as source:
            return json.load(source)

    if not archive_path.is_file():
        raise FileNotFoundError(
            f"Original archive not found at {archive_path}. "
            "Run this script with --archive followed by the path to the Netflix ZIP, "
            "or obtain netflix_original_distribution.json from your teammate."
        )

    user_counts = {}
    movie_counts = {}
    star_counts = [0] * 5
    with zipfile.ZipFile(archive_path) as archive:
        files = sorted(
            name for name in archive.namelist()
            if re.fullmatch(r"combined_data_[1-4]\.txt", Path(name).name)
        )
        if len(files) != 4:
            raise ValueError("Expected all four Netflix combined_data files.")
        for name in files:
            print(f"Calculating original distribution from {name}...", flush=True)
            movie_id = None
            movie_total = 0
            with archive.open(name) as raw_source:
                with io.BufferedReader(raw_source) as source:
                    for line in source:
                        line = line.rstrip()
                        if line.endswith(b":"):
                            if movie_id is not None:
                                movie_counts[movie_id] = movie_total
                            movie_id = int(line[:-1])
                            movie_total = 0
                        else:
                            user_text, rating_text, date_text = line.split(b",")
                            user = int(user_text)
                            rating = int(rating_text)
                            if not 1 <= rating <= 5:
                                raise ValueError("Source rating is outside the 1–5 scale.")
                            user_counts[user] = user_counts.get(user, 0) + 1
                            movie_total += 1
                            star_counts[rating - 1] += 1
            if movie_id is not None:
                movie_counts[movie_id] = movie_total

    user_counts = np.array(list(user_counts.values()), dtype=np.int64)
    movie_counts = np.array(list(movie_counts.values()), dtype=np.int64)
    summary = summarize_distribution(user_counts, movie_counts, star_counts)
    if (summary["users"], summary["movies"], summary["ratings"]) != (
        480189, 17770, 100480507
    ):
        raise ValueError("Original source counts do not match the full Netflix dataset.")
    if int(movie_counts.sum()) != summary["ratings"] or sum(star_counts) != summary["ratings"]:
        raise ValueError("Original distribution counts do not agree.")
    summary["source"] = "https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data"
    summary["source_files"] = files
    temporary_path = cache_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(summary, indent=2) + "\n")
    temporary_path.replace(cache_path)
    return summary


def print_comparison(original, sample):
    print("\nDataset distribution comparison")
    print(f"{'Statistic':<36}{'Original':>18}{'Our sample':>18}")

    # Build a list of rows so every statistic uses the same two-column format.
    rows = [
        ("Users", original["users"], sample["users"]),
        ("Movies", original["movies"], sample["movies"]),
        ("Known ratings", original["ratings"], sample["ratings"]),
        ("Entries rated (%)", original["density_percent"], sample["density_percent"]),
        ("Users with no ratings", original["empty_users"], sample["empty_users"]),
        ("Movies with no ratings", original["empty_movies"], sample["empty_movies"]),
        ("Users with no ratings (%)",
         100 * original["empty_users"] / original["users"],
         100 * sample["empty_users"] / sample["users"]),
        ("Movies with no ratings (%)",
         100 * original["empty_movies"] / original["movies"],
         100 * sample["empty_movies"] / sample["movies"]),
        ("Users with >=15 ratings", original["users_with_at_least_15"], sample["users_with_at_least_15"]),
        ("Users with >=15 ratings (%)",
         100 * original["users_with_at_least_15"] / original["users"],
         100 * sample["users_with_at_least_15"] / sample["users"]),
        ("Mean ratings per user", original["user_mean"], sample["user_mean"]),
        ("Mean ratings per movie", original["movie_mean"], sample["movie_mean"]),
    ]
    for position, label in enumerate(["minimum", "25%", "median", "75%", "maximum"]):
        rows.append((f"Ratings/user: {label}",
                     original["user_percentiles"][position], sample["user_percentiles"][position]))
        rows.append((f"Ratings/movie: {label}",
                     original["movie_percentiles"][position], sample["movie_percentiles"][position]))
    for label, full_value, sample_value in rows:
        full_text = f"{full_value:,.3f}".rstrip("0").rstrip(".")
        sample_text = f"{sample_value:,.3f}".rstrip("0").rstrip(".")
        print(f"{label:<36}{full_text:>18}{sample_text:>18}")

    print("\nStar-rating distribution (counts and percentage of known ratings)")
    print(f"{'Stars':<8}{'Original count':>18}{'Original %':>14}{'Sample count':>18}{'Sample %':>14}")
    for stars in range(1, 6):
        full_count = original["star_counts"][stars - 1]
        sample_count = sample["star_counts"][stars - 1]
        full_percent = 100 * full_count / original["ratings"]
        sample_percent = 100 * sample_count / sample["ratings"]
        print(f"{stars:<8}{full_count:>18,}{full_percent:>14.2f}{sample_count:>18,}{sample_percent:>14.2f}")


def compare_user_overlap(ratings, user_ids, expected_counts, archive_path, cache_path):
    # Sample 10,000 different unordered pairs from the same selected users.
    # Use identical pairs before and after restricting the movie columns.
    first, second = np.triu_indices(len(user_ids), k=1)
    rng = np.random.default_rng(11)
    chosen = rng.choice(len(first), size=min(10000, len(first)), replace=False)
    pairs = np.column_stack((first[chosen], second[chosen]))
    if len(pairs) == 0:
        raise ValueError("At least two users are needed to compare overlap.")

    original_overlap = None
    original_counts = None
    if cache_path.exists():
        with np.load(cache_path) as cached:
            if (np.array_equal(cached["user_ids"], user_ids)
                    and np.array_equal(cached["pairs"], pairs)
                    and np.array_equal(cached["original_user_counts"], expected_counts)):
                original_overlap = cached["original_overlap"]
                original_counts = cached["original_user_counts"]

    if original_overlap is None:
        if not archive_path.is_file():
            raise FileNotFoundError(
                "The original archive is needed to calculate new overlap statistics. "
                "Provide --archive PATH, or obtain the matching "
                "netflix_user_overlap.npz from your teammate."
            )
        histories = [set() for _ in user_ids]
        user_rows = {int(user): row for row, user in enumerate(user_ids)}
        with zipfile.ZipFile(archive_path) as archive:
            files = sorted(
                name for name in archive.namelist()
                if re.fullmatch(r"combined_data_[1-4]\.txt", Path(name).name)
            )
            if len(files) != 4:
                raise ValueError("Expected all four Netflix combined_data files.")
            for name in files:
                print(f"Reading sampled users' full histories from {name}...", flush=True)
                with archive.open(name) as raw_source:
                    with io.BufferedReader(raw_source) as source:
                        movie_id = None
                        for line in source:
                            line = line.rstrip()
                            if line.endswith(b":"):
                                movie_id = int(line[:-1])
                            else:
                                user = int(line.split(b",", 1)[0])
                                row = user_rows.get(user)
                                if row is not None:
                                    histories[row].add(movie_id)

        original_counts = np.array([len(history) for history in histories])
        if not np.array_equal(original_counts, expected_counts):
            raise ValueError("Full user histories do not match the sample's source counts.")
        original_overlap = np.array([
            len(histories[left] & histories[right]) for left, right in pairs
        ])
        temporary_path = cache_path.with_suffix(".npz.tmp")
        with temporary_path.open("wb") as output:
            np.savez_compressed(
                output, user_ids=user_ids, pairs=pairs,
                original_overlap=original_overlap, original_user_counts=original_counts,
            )
        temporary_path.replace(cache_path)

    observed = ~np.isnan(ratings)
    sample_histories = [set(np.flatnonzero(row)) for row in observed]
    sample_counts = observed.sum(axis=1)
    sample_overlap = np.array([
        len(sample_histories[left] & sample_histories[right]) for left, right in pairs
    ])
    if np.any(sample_overlap > original_overlap):
        raise ValueError("Subset overlap cannot exceed overlap in the original histories.")

    print(f"\nUser overlap: {len(pairs):,} random pairs, seed 11")
    print("Both columns use the same pairs from our selected users.")
    print("Full histories include all 17,770 movies; subset histories include 2,000.")
    print("These are pair-sample statistics, not a calculation over every Netflix user pair.")
    print(f"{'Statistic':<36}{'Full histories':>18}{'Our subset':>18}")
    rows = []
    for threshold in [0, 1, 3, 5]:
        if threshold == 0:
            full_percent = 100 * np.mean(original_overlap == 0)
            sample_percent = 100 * np.mean(sample_overlap == 0)
            label = "Pairs with no shared movies (%)"
        else:
            full_percent = 100 * np.mean(original_overlap >= threshold)
            sample_percent = 100 * np.mean(sample_overlap >= threshold)
            label = f"Pairs sharing >= {threshold} movies (%)"
        rows.append((label, full_percent, sample_percent))
    rows.append(("Mean shared movies", original_overlap.mean(), sample_overlap.mean()))
    full_percentiles = np.percentile(original_overlap, [0, 25, 50, 75, 100])
    sample_percentiles = np.percentile(sample_overlap, [0, 25, 50, 75, 100])
    for position, label in enumerate(["minimum", "25%", "median", "75%", "maximum"]):
        rows.append((f"Shared movies: {label}",
                     full_percentiles[position], sample_percentiles[position]))

    # Jaccard similarity divides the intersection by the union of rated movies.
    # Define it as zero when both histories are empty.
    full_union = original_counts[pairs[:, 0]] + original_counts[pairs[:, 1]] - original_overlap
    sample_union = sample_counts[pairs[:, 0]] + sample_counts[pairs[:, 1]] - sample_overlap
    full_jaccard = np.divide(original_overlap, full_union,
                             out=np.zeros(len(pairs)), where=full_union != 0)
    sample_jaccard = np.divide(sample_overlap, sample_union,
                               out=np.zeros(len(pairs)), where=sample_union != 0)
    rows.append(("Mean Jaccard similarity", full_jaccard.mean(), sample_jaccard.mean()))
    for label, full_value, sample_value in rows:
        print(f"{label:<36}{full_value:>18.3f}{sample_value:>18.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="View the sample and compare it with Netflix data.")
    parser.add_argument("--archive", type=Path, default=Path("/private/tmp/math514-netflix-prize.zip"))
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    file_path = folder / "netflix_sample_1000x2000.npz"
    cache_path = folder / "netflix_original_distribution.json"

    with np.load(file_path) as data:
        print("Arrays in the file:", data.files)
        ratings = data["ratings"]
        user_ids = data["user_ids"]
        original_user_counts = data["original_user_rating_counts"]
        source_metadata = json.loads(str(data["metadata"]))

    print("Matrix dimensions:", ratings.shape)
    print("Full ratings matrix:")
    np.set_printoptions(threshold=np.inf)
    print(ratings)
    np.savetxt(file_path.with_suffix(".csv"), ratings, delimiter=",")

    # A known rating is any entry that is not NaN.
    observed = ~np.isnan(ratings)
    sample = summarize_distribution(
        observed.sum(axis=1), observed.sum(axis=0),
        [np.count_nonzero(ratings == stars) for stars in range(1, 6)],
    )
    original = original_distribution(args.archive, cache_path)
    if (original["users"], original["movies"], original["ratings"]) != (
        source_metadata["source_users"], source_metadata["source_movies"],
        source_metadata["source_ratings"]
    ):
        raise ValueError("Original statistics do not match the sample's source dataset.")
    print_comparison(original, sample)
    compare_user_overlap(
        ratings, user_ids, original_user_counts, args.archive,
        folder / "netflix_user_overlap.npz",
    )
