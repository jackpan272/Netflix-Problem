import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def fit_movie_means(historical_ratings):
    """Learn movie averages using only historical users' observed ratings."""
    observed = ~np.isnan(historical_ratings)
    if not observed.any():
        raise ValueError("Historical data contains no known ratings.")
    global_mean = float(historical_ratings[observed].mean())
    counts = observed.sum(axis=0)
    movie_means = np.full(historical_ratings.shape[1], global_mean)
    np.divide(np.nansum(historical_ratings, axis=0), counts,
              out=movie_means, where=counts > 0)
    return movie_means, global_mean


def fit_user_adjustments(movie_means, ratings):
    """Average each user's known rating differences from the movie means."""
    observed = ~np.isnan(ratings)
    residuals = ratings - movie_means
    counts = observed.sum(axis=1)
    adjustments = np.zeros(len(ratings))
    np.divide(np.nansum(residuals, axis=1), counts,
              out=adjustments, where=counts > 0)
    return adjustments


def predict_ratings(movie_means, visible_ratings):
    """Estimate each new user's adjustment from their visible ratings only."""
    adjustments = fit_user_adjustments(movie_means, visible_ratings)
    return np.clip(movie_means + adjustments[:, None], 1, 5)


def rmse(predictions, holdout_ratings):
    """Score all known hidden ratings, weighting each rating equally."""
    if predictions.shape != holdout_ratings.shape:
        raise ValueError("Predictions and hidden ratings must have the same dimensions.")
    hidden = ~np.isnan(holdout_ratings)
    if not hidden.any() or not np.isfinite(predictions[hidden]).all():
        raise ValueError("Need hidden ratings and a finite prediction for each one.")
    errors = predictions[hidden] - holdout_ratings[hidden]
    return float(np.sqrt(np.mean(errors ** 2)))


def run_baseline(historical_path, evaluation_path):
    with np.load(evaluation_path) as data:
        visible = data["visible_ratings"]
        holdout = data["holdout_ratings"]
        metadata = json.loads(str(data["metadata"]))
    source_bytes = historical_path.read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != metadata["historical_csv_sha256"]:
        raise ValueError("Historical CSV has changed. Prepare evaluation data again.")
    historical = np.loadtxt(historical_path, delimiter=",", ndmin=2)
    if historical.shape[1] != visible.shape[1]:
        raise ValueError("Historical and new-user movie columns must match.")
    movie_means, global_mean = fit_movie_means(historical)
    predictions = predict_ratings(movie_means, visible)
    reference = np.full(holdout.shape, global_mean)
    hidden = ~np.isnan(holdout)
    historical_movie_seen = (~np.isnan(historical)).any(axis=0)

    print("Baseline: movie mean plus the new user's average visible-rating adjustment")
    print("Historical users:", len(historical))
    print("New users evaluated:", np.count_nonzero(hidden.any(axis=1)))
    print("Hidden ratings scored:", np.count_nonzero(hidden))
    print("Training global mean:", round(global_mean, 6))
    print("Global-mean reference RMSE:", round(rmse(reference, holdout), 6))
    print("Movie mean plus user adjustment RMSE:", round(rmse(predictions, holdout), 6))
    print("Hidden ratings requiring an unseen-movie fallback:",
          np.count_nonzero(hidden[:, ~historical_movie_seen]))


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run the first baseline on the shared hidden ratings.")
    parser.add_argument("--historical", type=Path,
                        default=folder.parent / "Initialization" / "user_split_90_10" / "historical_ratings.csv")
    parser.add_argument("--evaluation", type=Path, default=folder / "evaluation_data.npz")
    args = parser.parse_args()
    run_baseline(args.historical, args.evaluation)
