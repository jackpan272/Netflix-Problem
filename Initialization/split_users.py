import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np


def print_overlap_statistics(overlap):
    if overlap.size == 0:
        print("At least two users are needed for within-group overlap.")
        return
    print("Pairs with no shared movies (%):", round(100 * np.mean(overlap == 0), 3))
    for threshold in [1, 3, 5]:
        print(f"Pairs sharing >= {threshold} movies (%):", round(100 * np.mean(overlap >= threshold), 3))
    print("Mean shared movies:", round(float(overlap.mean()), 3))
    print("Median shared movies:", float(np.median(overlap)))


def print_user_distribution(historical_ratings, new_user_ratings):
    groups = [historical_ratings, new_user_ratings]
    masks = [~np.isnan(group) for group in groups]
    counts = [mask.sum(axis=1) for mask in masks]
    known = [group[mask] for group, mask in zip(groups, masks)]

    print("\nHistorical versus new-user distribution")
    print(f"{'Statistic':<42}{'Historical':>16}{'New':>16}")
    rows = [
        ("Users", len(groups[0]), len(groups[1])),
        ("Known ratings", len(known[0]), len(known[1])),
        ("Entries rated (%)", 100 * masks[0].mean(), 100 * masks[1].mean()),
        ("Mean ratings per user", counts[0].mean(), counts[1].mean()),
        ("Mean star rating",
         known[0].mean() if known[0].size else np.nan,
         known[1].mean() if known[1].size else np.nan),
    ]
    percentiles = [np.percentile(count, [0, 25, 50, 75, 100]) for count in counts]
    for position, label in enumerate(["minimum", "25%", "median", "75%", "maximum"]):
        rows.append((f"Ratings per user: {label}",
                     percentiles[0][position], percentiles[1][position]))
    rows.append(("Users with no ratings (%)",
                 100 * np.mean(counts[0] == 0), 100 * np.mean(counts[1] == 0)))
    for label, threshold in [
        ("Users with >=10 ratings (%)", 10),
        ("Users with >10 ratings (%)", 11),
        ("Users with >=15 ratings (%)", 15),
    ]:
        rows.append((label, 100 * np.mean(counts[0] >= threshold),
                     100 * np.mean(counts[1] >= threshold)))
    for label, old_value, new_value in rows:
        print(f"{label:<42}{old_value:>16,.3f}{new_value:>16,.3f}")

    print("\nStar-rating proportions among known ratings")
    print(f"{'Stars':<8}{'Old count':>14}{'Old %':>12}{'New count':>14}{'New %':>12}")
    for stars in range(1, 6):
        old_count = np.count_nonzero(known[0] == stars)
        new_count = np.count_nonzero(known[1] == stars)
        old_percent = 100 * old_count / known[0].size if known[0].size else np.nan
        new_percent = 100 * new_count / known[1].size if known[1].size else np.nan
        print(f"{stars:<8}{old_count:>14,}{old_percent:>12.2f}{new_count:>14,}{new_percent:>12.2f}")

    # int32 avoids the overflow that a small integer type could cause.
    indicators = [mask.astype(np.int32) for mask in masks]
    for label, group in zip(["historical users", "new users"], indicators):
        within_group = group @ group.T
        # Keep each unordered pair once and exclude users paired with themselves.
        overlap_pairs = within_group[np.triu_indices(len(group), k=1)]
        print(f"\nOverlap within {label}: {overlap_pairs.size:,} unique pairs")
        print_overlap_statistics(overlap_pairs)

    # Each entry pairs one new user with one historical user.
    overlap = indicators[1] @ indicators[0].T
    print(f"\nOverlap across all {overlap.size:,} historical/new-user pairs")
    print_overlap_statistics(overlap)
    print("New users sharing >=1 movie with an old user:", np.count_nonzero(np.any(overlap >= 1, axis=1)))
    print("New users sharing >=5 movies with an old user:", np.count_nonzero(np.any(overlap >= 5, axis=1)))

    historical_movie_seen = masks[0].any(axis=0)
    unsupported_ratings = np.count_nonzero(masks[1][:, ~historical_movie_seen])
    unsupported_percent = 100 * unsupported_ratings / known[1].size if known[1].size else np.nan
    print("\nNew-user known ratings on movies with no historical ratings:", unsupported_ratings)
    print("Percentage of new-user known ratings needing a movie fallback:", round(unsupported_percent, 3))
    print("Diagnostics use all known new-user ratings before the 10-rating reveal.")
    print("Similar distributions and overlap support evaluation; prediction accuracy still needs held-out testing.")


def split_users(input_path, output_directory, seed=11):
    # Each CSV row is a user. Each column keeps the same movie in both outputs.
    ratings = np.loadtxt(input_path, delimiter=",", ndmin=2)
    num_users, num_movies = ratings.shape
    if num_users < 2:
        raise ValueError("At least two users are needed for a user split.")
    known = ratings[~np.isnan(ratings)]
    if not np.isin(known, [1, 2, 3, 4, 5]).all():
        raise ValueError("Ratings must be integers from 1 to 5, or NaN for missing entries.")

    rng = np.random.default_rng(seed)
    num_new = min(num_users - 1, max(1, round(0.10 * num_users)))
    new_rows = np.sort(rng.choice(num_users, size=num_new, replace=False))
    historical_rows = np.setdiff1d(np.arange(num_users), new_rows)
    historical_ratings = ratings[historical_rows]
    new_user_ratings = ratings[new_rows]
    historical_counts = (~np.isnan(historical_ratings)).sum(axis=1)
    new_counts = (~np.isnan(new_user_ratings)).sum(axis=1)

    # These zero-based indices refer to rows in the input CSV, not Netflix IDs.
    # New users' known ratings include future answers for evaluation. Keep this
    # file out of shared-model training; select their 10 visible ratings later.
    metadata = {
        "input_csv": input_path.name,
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "seed": seed,
        "sampling": "Uniform new-user selection without replacement; remaining users are historical",
        "row_indexing": "Zero-based positions in the input CSV",
        "movie_columns": "Same columns and order as the input CSV",
        "new_user_ratings": "All known ratings retained; 10-rating reveal and holdout split not yet applied",
        "total_users": num_users,
        "movies": num_movies,
        "historical_users": len(historical_rows),
        "new_users": len(new_rows),
        "historical_row_indices": historical_rows.tolist(),
        "new_user_row_indices": new_rows.tolist(),
        "historical_known_ratings": int(historical_counts.sum()),
        "new_user_known_ratings": int(new_counts.sum()),
        "new_users_with_more_than_10_ratings": int((new_counts > 10).sum()),
        "new_users_with_at_least_15_ratings": int((new_counts >= 15).sum()),
        "movies_with_no_historical_ratings": int(np.all(np.isnan(historical_ratings), axis=0).sum()),
    }

    # Prepare every output together, then publish the directory in one rename.
    # An identical rerun is allowed; a different split needs a new output path.
    output_directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".user_split_", dir=output_directory.parent) as temporary:
        staged = Path(temporary) / "split"
        staged.mkdir()
        np.savetxt(staged / "historical_ratings.csv", historical_ratings, delimiter=",")
        np.savetxt(staged / "new_user_ratings.csv", new_user_ratings, delimiter=",")
        (staged / "split_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        if not output_directory.exists():
            staged.rename(output_directory)
        else:
            for path in staged.iterdir():
                existing = output_directory / path.name
                if not existing.is_file() or existing.read_bytes() != path.read_bytes():
                    raise FileExistsError(
                        f"{output_directory} already contains different output. "
                        "Use --output with a new directory to save a different split."
                    )

    print(f"Historical users: {len(historical_rows)}; shape: {historical_ratings.shape}")
    print(f"New users: {len(new_rows)}; shape: {new_user_ratings.shape}")
    print("Known historical ratings:", metadata["historical_known_ratings"])
    print("Known new-user ratings:", metadata["new_user_known_ratings"])
    print("New users with more than 10 ratings:", metadata["new_users_with_more_than_10_ratings"])
    print("New users with at least 15 ratings:", metadata["new_users_with_at_least_15_ratings"])
    print("Movies with no historical ratings:", metadata["movies_with_no_historical_ratings"])
    print("New-user ratings still include future evaluation answers.")
    print(f"Saved files in {output_directory}")
    print_user_distribution(historical_ratings, new_user_ratings)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Split iteration 2 users into 90% historical and 10% new.")
    parser.add_argument("--input", type=Path, default=folder / "netflix_sample_1000x2000_2.csv")
    parser.add_argument("--output", type=Path, default=folder / "user_split_90_10")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    split_users(args.input, args.output, args.seed)
