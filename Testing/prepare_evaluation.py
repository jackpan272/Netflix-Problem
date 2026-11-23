import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def prepare_evaluation(split_folder, output_path, seed=11):
    new_path = split_folder / "new_user_ratings.csv"
    historical_path = split_folder / "historical_ratings.csv"
    ratings = np.loadtxt(new_path, delimiter=",", ndmin=2)
    with (split_folder / "split_metadata.json").open() as source:
        split_metadata = json.load(source)
    if ratings.shape != (split_metadata["new_users"], split_metadata["movies"]):
        raise ValueError("New-user CSV dimensions do not match the saved user split.")
    if not np.isin(ratings[~np.isnan(ratings)], [1, 2, 3, 4, 5]).all():
        raise ValueError("Expected ratings from 1 to 5, with NaN for unknown entries.")

    rng = np.random.default_rng(seed)
    visible = np.full(ratings.shape, np.nan)
    holdout = np.full(ratings.shape, np.nan)
    for row in range(len(ratings)):
        known_movies = np.flatnonzero(~np.isnan(ratings[row]))
        revealed = rng.choice(known_movies, size=min(10, len(known_movies)), replace=False)
        visible[row, revealed] = ratings[row, revealed]
        hidden = np.setdiff1d(known_movies, revealed)
        holdout[row, hidden] = ratings[row, hidden]

    visible_mask = ~np.isnan(visible)
    hidden_mask = ~np.isnan(holdout)
    if np.any(visible_mask & hidden_mask):
        raise ValueError("A rating appears in both the visible and hidden sets.")
    if not np.array_equal(visible_mask | hidden_mask, ~np.isnan(ratings)):
        raise ValueError("Some original ratings were lost or invented.")
    eligible = hidden_mask.any(axis=1)
    metadata = {
        "seed": seed,
        "historical_csv_sha256": hashlib.sha256(historical_path.read_bytes()).hexdigest(),
        "new_user_csv_sha256": hashlib.sha256(new_path.read_bytes()).hexdigest(),
        "movie_columns": "Same order as the historical and new-user CSV files",
        "visible_rule": "Uniformly reveal 10 known ratings per new user, or all if fewer than 10",
        "holdout_rule": "All remaining known ratings; originally missing ratings remain NaN",
        "new_users": len(ratings),
        "evaluated_users": int(eligible.sum()),
        "users_without_holdout": int((~eligible).sum()),
        "visible_ratings": int(visible_mask.sum()),
        "hidden_ratings": int(hidden_mask.sum()),
    }
    if metadata["hidden_ratings"] == 0:
        raise ValueError("No hidden ratings remain for evaluation.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".npz.tmp")
    with temporary_path.open("wb") as output:
        np.savez_compressed(
            output, visible_ratings=visible, holdout_ratings=holdout,
            new_user_row_indices=np.array(split_metadata["new_user_row_indices"]),
            metadata=np.array(json.dumps(metadata)),
        )
    temporary_path.replace(output_path)
    print(json.dumps(metadata, indent=2))
    print(f"Saved {output_path}")


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Prepare new users' 10 clues and hidden answers.")
    parser.add_argument("--split", type=Path, default=folder.parent / "Initialization" / "user_split_90_10")
    parser.add_argument("--output", type=Path, default=folder / "evaluation_data.npz")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    prepare_evaluation(args.split, args.output, args.seed)
