"""Plot an existing neural-network run without retraining or selecting models."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_results(results_path, output):
    report = json.loads(results_path.read_text())
    history = report["history"]
    epochs = np.array([row["epoch"] for row in history])
    training = np.array([row["training_masked_rmse"] for row in history])
    validation = np.array([row["validation_rmse"] for row in history])
    selected = report["selected_epochs"]
    assert len(epochs) and np.isfinite(training).all() and np.isfinite(validation).all()
    if selected:
        assert np.isclose(validation[epochs == selected][0], report["selected_validation_rmse"])

    # Check that final scores still refer to the same predictions and data.
    with np.load(results_path.parent / "predictions.npz") as data:
        predictions = data["predictions"]
    with np.load(Path(report["settings"]["evaluation"])) as data:
        hidden = data["holdout_ratings"]
    mask = np.isfinite(hidden)
    score = np.sqrt(np.mean((predictions[mask] - hidden[mask]) ** 2))
    assert np.isclose(score, report["final_selected_model_rmse"])
    assert mask.sum() == report["hidden_ratings_scored"]

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.facecolor": "white"})
    output.mkdir(parents=True, exist_ok=True)

    def save(fig, stem):
        for extension in ("pdf", "png"):
            fig.savefig(output / (stem + "." + extension), dpi=220, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.7), layout="constrained")
    ax.plot(epochs, training, color="#0072B2", linewidth=1.5,
            label="Training (resampled targets)")
    ax.plot(epochs, validation, color="#D55E00", linewidth=2,
            label="Validation (fixed targets)")
    ax.axhline(report["validation_baseline_rmse"], color="#555555", linestyle="--",
               label=f"Validation baseline ({report['validation_baseline_rmse']:.4f})")
    if selected:
        ax.scatter([selected], [report["selected_validation_rmse"]], color="#D55E00", zorder=5)
        ax.annotate(f"Selected epoch {selected}\nvalidation RMSE {report['selected_validation_rmse']:.4f}",
                    xy=(selected, report["selected_validation_rmse"]),
                    xytext=(0.52, 0.98), textcoords="axes fraction", fontsize=9,
                    arrowprops={"arrowstyle": "->", "color": "#555555"}, va="top")
    ax.set(xlabel="Epoch", ylabel="RMSE (stars)", title="Neural-network learning curves",
           xlim=(1, int(epochs.max())))
    ax.set_ylim(float(training.min()) - 0.005, report["validation_baseline_rmse"] + 0.018)
    ax.grid(axis="y", alpha=0.18)
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    save(fig, "supervised_learning_curves")

    baseline, model = report["final_baseline_rmse"], report["final_selected_model_rmse"]
    improvement = 100 * (baseline - model) / baseline
    fig, ax = plt.subplots(figsize=(6.0, 3.6), layout="constrained")
    bars = ax.bar(["Baseline", "Neural network"], [baseline, model], width=0.55,
                  color=["#777777", "#0072B2"], zorder=3)
    ax.bar_label(bars, labels=[f"{baseline:.4f}", f"{model:.4f}"], padding=5, fontsize=11)
    ax.set(ylabel="RMSE (stars)", ylim=(0, 1.12 * max(baseline, model)),
           title=f"Final new-user holdout\n{report['hidden_ratings_scored']:,} hidden ratings; "
                 f"{report['evaluation_users_scored']} users scored")
    ax.text(0.5, 0.96, f"{improvement:.2f}% lower RMSE", transform=ax.transAxes,
            ha="center", va="top", fontsize=10)
    ax.grid(axis="y", alpha=0.18, zorder=0)
    save(fig, "supervised_vs_baseline")
    print(f"Baseline {baseline:.6f}; neural network {model:.6f}; improvement {improvement:.2f}%")
    print(f"Saved PNG and PDF figures to {output}")


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=folder / "results/results.json")
    parser.add_argument("--output", type=Path, default=folder / "figures")
    args = parser.parse_args()
    plot_results(args.results, args.output)
