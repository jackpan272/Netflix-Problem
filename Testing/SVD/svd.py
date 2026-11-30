import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

# Find the shared baseline when running this file directly from the SVD folder.
testing_folder = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(testing_folder))
from baseline import fit_movie_means, fit_user_adjustments, predict_ratings, rmse


def fit_svd(historical_ratings, rank=3):
    """Learn movie directions using only historical users' ratings."""
    if historical_ratings.ndim != 2:
        raise ValueError("Historical ratings must be a two-dimensional matrix.")
    if not 1 <= rank <= min(historical_ratings.shape):
        raise ValueError("Rank must be between 1 and the smaller matrix dimension.")

    movie_means, _ = fit_movie_means(historical_ratings)
    user_adjustments = fit_user_adjustments(movie_means, historical_ratings)

    # Known entries are deviations from the movie mean plus user adjustment.
    residuals = historical_ratings - movie_means - user_adjustments[:, None]
    # A missing residual of zero means initially assuming the baseline prediction.
    completed_residuals = np.where(np.isnan(residuals), 0.0, residuals)

    U, singular_values, Vt = np.linalg.svd(completed_residuals, full_matrices=False)
    # Convention: P = U_k Sigma_k and Q = V_k, so each row of Q is a movie vector.
    movie_factors = Vt[:rank, :].T.copy()
    # A movie with no historical ratings has no learned interaction information.
    unseen_movies = np.all(np.isnan(historical_ratings), axis=0)
    movie_factors[unseen_movies] = 0.0
    return movie_means, movie_factors, singular_values


def predict_svd(movie_means, movie_factors, visible_ratings):
    """Fit each new user's coordinates from their visible ratings, then predict."""
    if visible_ratings.ndim != 2 or visible_ratings.shape[1] != len(movie_means):
        raise ValueError("Visible ratings must use the same movie columns as training.")
    if movie_factors.ndim != 2 or movie_factors.shape[0] != len(movie_means):
        raise ValueError("Need one factor row per movie.")

    user_adjustments = fit_user_adjustments(movie_means, visible_ratings)
    user_factors = np.zeros((len(visible_ratings), movie_factors.shape[1]))
    for user in range(len(visible_ratings)):
        known_movies = np.flatnonzero(~np.isnan(visible_ratings[user]))
        design = movie_factors[known_movies]
        targets = (visible_ratings[user, known_movies]
                   - movie_means[known_movies] - user_adjustments[user])
        # Solve min ||Q_known p - z||^2 using ordinary least squares.
        user_factors[user] = np.linalg.lstsq(design, targets, rcond=None)[0]

    predictions = (movie_means + user_adjustments[:, None]
                   + user_factors @ movie_factors.T)
    return np.clip(predictions, 1, 5)


def run_svd(historical_path, evaluation_path, rank):
    with np.load(evaluation_path, allow_pickle=False) as data:
        visible = data["visible_ratings"]
        holdout = data["holdout_ratings"]
        metadata = json.loads(str(data["metadata"]))

    source_bytes = historical_path.read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != metadata["historical_csv_sha256"]:
        raise ValueError("Historical CSV has changed. Prepare evaluation data again.")
    historical = np.loadtxt(historical_path, delimiter=",", ndmin=2)
    if historical.shape[1] != visible.shape[1]:
        raise ValueError("Historical and new-user movie columns must match.")

    movie_means, movie_factors, singular_values = fit_svd(historical, rank)
    # Neither fitting function receives the holdout answers.
    predictions = predict_svd(movie_means, movie_factors, visible)
    baseline_predictions = predict_ratings(movie_means, visible)
    hidden = ~np.isnan(holdout)

    print("Method: baseline-centered truncated SVD with ordinary least squares")
    print("Historical matrix shape:", historical.shape)
    print("Rank:", rank)
    print("Movie factor matrix shape:", movie_factors.shape)
    print("Retained singular values:", singular_values[:rank])
    print("New users evaluated:", np.count_nonzero(hidden.any(axis=1)))
    print("Hidden ratings scored:", np.count_nonzero(hidden))
    print("Baseline RMSE:", round(rmse(baseline_predictions, holdout), 6))
    print("SVD RMSE:", round(rmse(predictions, holdout), 6))
    print("This is a fixed-rank holdout score; use separate validation ratings to choose rank.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict new-user ratings using truncated SVD.")
    parser.add_argument("--historical", type=Path,
                        default=testing_folder.parent / "Initialization" / "user_split_90_10" / "historical_ratings.csv")
    parser.add_argument("--evaluation", type=Path, default=testing_folder / "evaluation_data.npz")
    parser.add_argument("--rank", type=int, default=3)
    args = parser.parse_args()
    run_svd(args.historical, args.evaluation, args.rank)
