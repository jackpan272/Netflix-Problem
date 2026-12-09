"""A NumPy-only, one-hidden-layer network for sparse movie ratings."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

# Reuse the project's existing baseline rather than inventing another definition.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline import fit_movie_means, fit_user_adjustments, predict_ratings, rmse


def split_clues(ratings, rng, training=False, clues=10):
    """Hide observed answers. Never invent targets for originally missing cells."""
    visible = np.full_like(ratings, np.nan)
    targets = np.full_like(ratings, np.nan)
    for u, row in enumerate(ratings):
        known = np.flatnonzero(np.isfinite(row))
        # Sparse historical users can train with fewer clues, leaving one target.
        count = min(clues, max(0, len(known) - 1)) if training else min(clues, len(known))
        support = rng.choice(known, size=count, replace=False)
        visible[u, support] = row[support]
        hidden = np.setdiff1d(known, support)
        targets[u, hidden] = row[hidden]
    return visible, targets


def encode(visible, movie_means):
    """Return x = [revealed residuals, observed mask], and the un-clipped baseline."""
    mask = np.isfinite(visible)
    adjustment = fit_user_adjustments(movie_means, visible)
    baseline = movie_means[None, :] + adjustment[:, None]
    residuals = np.where(mask, visible - baseline, 0.0)
    return np.concatenate((residuals, mask.astype(float)), axis=1), baseline


class Network:
    def __init__(self, movies, hidden=16, seed=11):
        rng = np.random.default_rng(seed)
        # Small independent random weights break symmetry between hidden units.
        # These initial weights are guesses, not learned movie features.
        self.params = {
            "W1": rng.normal(0, 1 / np.sqrt(2 * movies), (2 * movies, hidden)),
            "c1": np.zeros(hidden),
            "W2": rng.normal(0, 1 / np.sqrt(movies), (hidden, movies)),
            "c2": np.zeros(movies),
        }

    def forward(self, x):
        # Users are rows in the code (the transpose of the column-vector math).
        q = np.tanh(x @ self.params["W1"] + self.params["c1"])
        return q @ self.params["W2"] + self.params["c2"]

    def loss_and_gradients(self, x, targets, weight_decay=1e-4):
        """Masked squared error plus lambda * sum of squared weight entries."""
        mask = np.isfinite(targets)
        count = int(mask.sum())
        if count == 0:
            raise ValueError("A training batch needs at least one hidden known rating.")
        q = np.tanh(x @ self.params["W1"] + self.params["c1"])
        output = q @ self.params["W2"] + self.params["c2"]
        errors = np.where(mask, output - targets, 0.0)
        loss = float(np.sum(errors ** 2) / count)
        loss += weight_decay * sum(float(np.sum(self.params[k] ** 2)) for k in ("W1", "W2"))
        delta_out = 2 * errors / count
        delta_hidden = (delta_out @ self.params["W2"].T) * (1 - q ** 2)
        gradients = {
            "W2": q.T @ delta_out + 2 * weight_decay * self.params["W2"],
            "c2": delta_out.sum(axis=0),
            "W1": x.T @ delta_hidden + 2 * weight_decay * self.params["W1"],
            "c1": delta_hidden.sum(axis=0),
        }
        return loss, gradients


def predictions(network, visible, movie_means, trained=True, batch_size=64):
    result = np.empty_like(visible)
    for start in range(0, len(visible), batch_size):
        rows = slice(start, start + batch_size)
        x, baseline = encode(visible[rows], movie_means)
        correction = network.forward(x) if trained else np.zeros_like(baseline)
        # No clues means no personalized evidence: retain the baseline.
        correction[~np.isfinite(visible[rows]).any(axis=1)] = 0
        result[rows] = np.clip(baseline + correction, 1, 5)
    return result


def train_epoch(network, ratings, movie_means, rng, velocity, args):
    eligible = np.flatnonzero(np.isfinite(ratings).sum(axis=1) >= 2)
    order = rng.permutation(eligible)
    squared_error, count = 0.0, 0
    for start in range(0, len(order), args.batch_size):
        batch = ratings[order[start:start + args.batch_size]]
        visible, hidden = split_clues(batch, rng, training=True)
        x, baseline = encode(visible, movie_means)
        targets = hidden - baseline
        loss, gradients = network.loss_and_gradients(x, targets, args.weight_decay)
        if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in gradients.values()):
            raise ValueError("Training became non-finite; reduce --learning-rate.")
        for name in network.params:
            # Momentum SGD was available before 2006; no modern optimizer needed.
            velocity[name] *= args.momentum
            velocity[name] += gradients[name]
            network.params[name] -= args.learning_rate * velocity[name]
        mask = np.isfinite(hidden)
        error = (network.forward(x) - targets)[mask]
        squared_error += float(error @ error)
        count += len(error)
    return float(np.sqrt(squared_error / count))


def train_for_epochs(ratings, means, epochs, args):
    network = Network(ratings.shape[1], args.hidden, args.seed)
    velocity = {name: np.zeros_like(value) for name, value in network.params.items()}
    rng = np.random.default_rng(args.seed + 2)
    for epoch in range(epochs):
        train_epoch(network, ratings, means, rng, velocity, args)
    return network


def score(network, visible, hidden, means, coverage, trained):
    pred = predictions(network, visible, means, trained=trained)
    # No historical ratings means the network cannot learn this output reliably.
    pred[:, ~coverage] = predict_ratings(means, visible)[:, ~coverage]
    return rmse(pred, hidden)


def run(args):
    historical = np.loadtxt(args.historical, delimiter=",", ndmin=2)
    if not np.isin(historical[np.isfinite(historical)], [1, 2, 3, 4, 5]).all():
        raise ValueError("Expected 1-5 historical ratings and NaN for missing entries.")
    eligible = np.flatnonzero(np.isfinite(historical).sum(axis=1) > 10)
    if len(eligible) < 2:
        raise ValueError("Need at least two historical users with more than ten ratings.")
    rng = np.random.default_rng(args.seed + 1)
    n_validation = min(len(eligible) - 1, max(1, round(len(historical) * 0.2)))
    validation_rows = np.sort(rng.choice(eligible, n_validation, replace=False))
    fit_rows = np.setdiff1d(np.arange(len(historical)), validation_rows)
    fit, validation = historical[fit_rows], historical[validation_rows]
    means, _ = fit_movie_means(fit)
    coverage = np.isfinite(fit).any(axis=0)
    val_visible, val_hidden = split_clues(validation, rng)
    network = Network(historical.shape[1], args.hidden, args.seed)
    velocity = {name: np.zeros_like(value) for name, value in network.params.items()}
    training_rng = np.random.default_rng(args.seed + 2)
    baseline_validation = rmse(predict_ratings(means, val_visible), val_hidden)
    best_score, best_epoch = baseline_validation, 0
    history = []
    print(f"Historical fit/validation users: {len(fit)}/{len(validation)}", flush=True)
    print(f"Validation baseline RMSE: {baseline_validation:.6f}", flush=True)
    print(f"Parameters: {sum(p.size for p in network.params.values()):,}", flush=True)
    for epoch in range(1, args.epochs + 1):
        train_error = train_epoch(network, fit, means, training_rng, velocity, args)
        validation_error = score(network, val_visible, val_hidden, means, coverage, True)
        history.append({"epoch": epoch, "training_masked_rmse": train_error,
                        "validation_rmse": validation_error})
        if validation_error < best_score - 1e-6:
            best_score, best_epoch = validation_error, epoch
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch}: train {train_error:.6f}; validation {validation_error:.6f}", flush=True)
        if epoch - best_epoch >= args.patience:
            break

    # Select epoch count using historical validation users only, then refit using
    # all historical users. The existing new-user holdout has not been opened yet.
    final_means, _ = fit_movie_means(historical)
    final_network = train_for_epochs(historical, final_means, best_epoch, args)
    with np.load(args.evaluation, allow_pickle=False) as data:
        visible = data["visible_ratings"]
        hidden = data["holdout_ratings"]
        metadata = json.loads(str(data["metadata"]))
    if hashlib.sha256(args.historical.read_bytes()).hexdigest() != metadata["historical_csv_sha256"]:
        raise ValueError("Historical CSV differs from the evaluation data's recorded source.")
    if visible.shape != hidden.shape or visible.shape[1] != historical.shape[1]:
        raise ValueError("Historical and evaluation movie columns must match.")
    if np.any(np.isfinite(visible) & np.isfinite(hidden)):
        raise ValueError("Visible and hidden evaluation ratings overlap.")
    pred = predictions(final_network, visible, final_means, trained=best_epoch > 0)
    final_baseline = predict_ratings(final_means, visible)
    final_coverage = np.isfinite(historical).any(axis=0)
    pred[:, ~final_coverage] = final_baseline[:, ~final_coverage]
    report = {
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "historical_fit_users": len(fit), "historical_validation_users": len(validation),
        "validation_baseline_rmse": baseline_validation,
        "selected_validation_rmse": best_score, "selected_epochs": best_epoch,
        "selected_model": "neural network" if best_epoch else "baseline fallback",
        "final_baseline_rmse": rmse(final_baseline, hidden),
        "final_selected_model_rmse": rmse(pred, hidden),
        "evaluation_users_scored": int(np.isfinite(hidden).any(axis=1).sum()),
        "hidden_ratings_scored": int(np.isfinite(hidden).sum()),
        "historical_csv_sha256": metadata["historical_csv_sha256"],
        "history": history,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.output / "predictions.npz", predictions=pred)
    np.savez_compressed(args.output / "model.npz", **final_network.params,
                        movie_means=final_means, historical_movie_coverage=final_coverage,
                        selected_epochs=np.array(best_epoch),
                        validation_user_rows=validation_rows,
                        metadata=np.array(json.dumps({k: v for k, v in report.items() if k != "history"})))
    print(f"Selected epochs: {best_epoch} ({report['selected_model']})", flush=True)
    print(f"Final baseline RMSE: {report['final_baseline_rmse']:.6f}", flush=True)
    print(f"Final selected model RMSE: {report['final_selected_model_rmse']:.6f}", flush=True)
    print(f"Saved results to {args.output}", flush=True)


def main():
    folder = Path(__file__).resolve().parent
    project = folder.parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", type=Path, default=project / "Initialization/user_split_90_10/historical_ratings.csv")
    parser.add_argument("--evaluation", type=Path, default=folder.parent / "evaluation_data.npz")
    parser.add_argument("--output", type=Path, default=folder / "results")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    if min(args.epochs, args.hidden, args.batch_size, args.patience) < 1:
        parser.error("Epochs, hidden units, batch size and patience must be positive.")
    if args.learning_rate <= 0 or args.weight_decay < 0 or not 0 <= args.momentum < 1:
        parser.error("Need positive learning rate, nonnegative decay and momentum in [0,1).")
    run(args)


if __name__ == "__main__":
    main()
