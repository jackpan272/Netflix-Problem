# Supervised learning

This folder implements a NumPy feedforward network. 
It learns to predict other observed ratings from a small set of revealed ratings.


## Run

From the repository root:

```sh
python3 "Testing/supervised learning/neural_network.py"
```

NumPy is the only external dependency. Defaults: 16 hidden units, batches of 64,
100 maximum epochs, learning rate 0.1, momentum 0.9, weight penalty 0.0001,
and seed 11. Example changes:

```sh
python3 "Testing/supervised learning/neural_network.py" --hidden 8 --epochs 50
```

Each run writes local results under `results/`: `results.json` contains settings,
validation history and final scores; `predictions.npz` contains final rating
predictions; `model.npz` contains weights, movie means, coverage and metadata.
These generated outputs are ignored by this folder's `.gitignore`.
Changing the output directory lets you retain an earlier run.

## Data flow and math

1. Use the existing baseline functions in `Testing/baseline.py`. A movie mean is
   learned from historical ratings, with the historical global mean as fallback
   for movies without observations. A user's adjustment is the average of
   `(revealed rating - movie mean)`, using only their input ratings.
2. Form the baseline `a_i = movie_mean_i + user_adjustment`. At revealed movies,
   the input residual is `rating_i - a_i`; elsewhere it is zero. Concatenate
   these 2,000 values with a 2,000-entry reveal mask. The mask distinguishes a
   genuine zero residual from a missing input. Targets never enter this input.
3. In column-vector math, `q = tanh(W1 x + c1)` and `e_hat = W2 q + c2`.
   The code batches users as rows, so it stores transposed weight matrices:
   `q = tanh(X @ W1 + c1)`, `e_hat = q @ W2 + c2`.
4. Add the baseline to obtain predicted ratings. The output layer is linear;
   tanh bounds hidden activations, not the output residuals.
5. During training, split each historical user's observed ratings into input
   clues and hidden targets. Normally reveal ten; if there are only 2-10 ratings,
   reveal all but one to retain a target. Users with fewer than two ratings
   do not supply network training examples. Resample clues each epoch.
6. Minimize mean squared residual error on hidden observed targets, plus
   `lambda * (sum(W1**2) + sum(W2**2))`. Biases are not penalized. Originally
   missing entries contribute no error. Within each batch, each target rating
   receives equal weight. High-activity users therefore supply more targets.
7. Backpropagation computes the derivatives; momentum SGD updates the weights.
   Both weight matrices start as independent small normal random values, with
   standard deviations `1/sqrt(4000)` and `1/sqrt(2000)` respectively. Biases start
   at zero. Starting all weights at zero would keep hidden units symmetric.

Small weights are not an end in themselves. The penalty discourages extreme
corrections supported by few examples. It can also underfit; validation should
determine whether it helps. This run does not search a grid of penalty values.

## Validation and final evaluation

- Reserve up to 20% of historical users as validation users, uniformly sampled
  among those with more than ten ratings. The remainder supplies training data.
  This eligibility condition changes the validation user population.
- Fit validation-stage movie means using training users only. Reveal exactly ten
  validation ratings per user once, then score their other observed ratings.
  The validation targets never enter network inputs, gradients or movie means.
- Select the epoch count with lowest clipped validation RMSE. The unchanged
  baseline is also a candidate. Stop after 20 epochs without a new best result.
- Reinitialize and refit for that many epochs on all historical users. Then load
  the existing `Testing/evaluation_data.npz` and score the same new-user hidden
  ratings as the shared baseline. This holdout is not used to choose epochs.
- If no epoch beats the validation baseline, select the baseline fallback.
  A saved model with `selected_epochs == 0` means use baseline predictions,
  rather than the saved randomly initialized network's output.
- Clip predicted ratings to [1,5] for scoring, matching the shared baseline.
  For movies without historical ratings, or users without any clues, use the
  baseline. Predictions remain fractional.
- The evaluation file's historical-source hash must match the CSV. This does
  not prove that the holdout was never examined in other project experiments.
  Repeated tuning based on its reported scores would compromise final testing.

The network can be worse than the baseline. More masked examples from the same
users do not create more independent users. Report outcomes without assuming
that greater complexity must improve recommendations.

## Memory and checks

For 2,000 movies and 16 hidden units, the model has 98,016 parameters (about
0.75 MiB in float64). Weights, gradients and momentum use only a few MiB.
One 64-user input batch uses about 2 MiB. Dense rating arrays and masks add tens
of MiB; this is comfortably within 24 GB of RAM. No GPU is required.

```sh
python3 -m unittest discover -s "Testing/supervised learning" -p 'test_*.py'
```

Tests check every parameter's derivative against finite differences on a small
masked example, observed-zero mask behavior, separation of input and targets,
and learning on a small synthetic preference task.

## Graphs from saved results

After training, run `python3 "Testing/Supervised Learning/plot_results.py"`
from the project root. This requires Matplotlib and NumPy and does not retrain
the model. It checks the saved final predictions against the recorded RMSE,
then writes PDF and PNG learning curves and a final baseline comparison to
`figures/`. Compare validation with its validation baseline, and final holdout
with its final baseline; they contain different users and ratings.
