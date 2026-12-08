#Block 1: imports and settings------------------
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent            # .../Testing/Low-rank approximation
ROOT = HERE.parent.parent                         # .../Netflix-Problem
HISTORICAL_CSV = ROOT / "Initialization" / "user_split_90_10" / "historical_ratings.csv"
EVALUATION_NPZ = ROOT / "Testing" / "evaluation_data.npz"

K = 10          # rank k: number of "taste directions" we keep
LAM = 1.0       # small ridge penalty so the 10-equation solve stays stable

#Block 2: load $A$ (900 × 2000, NaN = unrated)------------------
A = np.loadtxt(HISTORICAL_CSV, delimiter=",", ndmin=2)
observed = ~np.isnan(A)
print("Historical matrix:", A.shape, f"| density {observed.mean():.2%}")

#Block 3: centre by movie means $\mu_j$------------------
# mu_j = average rating of movie j over historical users (global mean if nobody rated it)
global_mean = np.nanmean(A)
counts = observed.sum(axis=0)
mu = np.where(counts > 0, np.nansum(A, axis=0) / np.maximum(counts, 1), global_mean)

# A_c[i, j] = A[i, j] - mu_j where rated, 0 where unrated ("nothing beyond the movie mean")
A_c = np.where(observed, A - mu, 0.0)

#Block 4: truncated SVD $A_c \approx U_k\Sigma_k V_k^\top$------------------
U, sigma, Vt = np.linalg.svd(A_c, full_matrices=False)
V_k = Vt[:K].T                                    # 2000 x k, columns v_1..v_k
print(f"Kept k = {K}; top singular values:", np.round(sigma[:K], 2))

#Block 5: predict one new user (the theory)------------------
def predict_user(movie_idx, ratings, V_k=V_k, mu=mu, lam=LAM, clip=True):
    """
    movie_idx = the set S, ratings = the user's ratings on S.
    Model:  a ≈ mu + c·1 + V_k x
    Solve on the rows in S:
        B = [1 | V_k[S, :]],  b = ratings - mu_S
        z_hat = (B^T B + lam I)^{-1} B^T b,  z_hat = (c, x_hat)
    clip=True  -> values in [1, 5]  (use for RMSE and for display)
    clip=False -> raw scores        (use for ranking: no ties at 5.00)
    """
    S = np.asarray(movie_idx)
    k = V_k.shape[1]
    B = np.column_stack([np.ones(len(S)), V_k[S, :]])
    b = np.asarray(ratings, dtype=float) - mu[S]
    z_hat = np.linalg.solve(B.T @ B + lam * np.eye(k + 1), B.T @ b)
    c, x_hat = z_hat[0], z_hat[1:]
    raw = mu + c + V_k @ x_hat                     # unclipped score for every movie
    return np.clip(raw, 1, 5) if clip else raw

#Block 6: testing---------------------
data = np.load(EVALUATION_NPZ)
visible, holdout = data["visible_ratings"], data["holdout_ratings"]

predictions = np.full(visible.shape, np.nan)
for u in range(len(visible)):
    S = np.flatnonzero(~np.isnan(visible[u]))     # this user's 10 visible movies
    predictions[u] = predict_user(S, visible[u, S])

hidden = ~np.isnan(holdout)
rmse = np.sqrt(np.mean((predictions[hidden] - holdout[hidden]) ** 2))
rmse_mean = np.sqrt(np.mean((np.broadcast_to(mu, holdout.shape)[hidden] - holdout[hidden]) ** 2))
print(f"Users scored: {hidden.any(axis=1).sum()} | hidden ratings: {hidden.sum()}")
print(f"Movie-mean only RMSE : {rmse_mean:.4f}")
print(f"Low-rank (k={K}) RMSE: {rmse:.4f}")

#Block 7, compare ranks k------------------
for k in [1, 2, 5, 10, 20, 40]:
    Vk = Vt[:k].T
    P = np.array([predict_user(np.flatnonzero(~np.isnan(r)), r[~np.isnan(r)], V_k=Vk)
                  for r in visible])
    print(f"k = {k:>2}: RMSE {np.sqrt(np.mean((P[hidden] - holdout[hidden]) ** 2)):.4f}")

#mass test function, tests this en mass:
def mass_test():
    """Stress-test predict_user against known ground truths. No arguments."""
    rng = np.random.default_rng(0)          # fixed seed -> same results every run
    TRIALS, N_SHOW = 20, 10                 # random S per user, size of S

    # ---- Test 1: real new users, many random splits S | H ----
    truth = np.where(np.isnan(visible), holdout, visible)   # all known ratings per user
    rmse_model, rmse_mean = [], []
    for t in range(TRIALS):
        err_m, err_b = [], []
        for r in truth:
            known = np.flatnonzero(~np.isnan(r))
            if len(known) <= N_SHOW:        # need something left over to grade
                continue
            S = rng.choice(known, N_SHOW, replace=False)     # what the model sees
            H = np.setdiff1d(known, S)                       # what we grade on
            pred = predict_user(S, r[S])
            err_m.append(pred[H] - r[H])
            err_b.append(mu[H] - r[H])
        rmse_model.append(np.sqrt(np.mean(np.concatenate(err_m) ** 2)))
        rmse_mean.append(np.sqrt(np.mean(np.concatenate(err_b) ** 2)))
    print(f"[1] Real users, {TRIALS} random splits:")
    print(f"    movie-mean RMSE {np.mean(rmse_mean):.4f} ± {np.std(rmse_mean):.4f}")
    print(f"    low-rank   RMSE {np.mean(rmse_model):.4f} ± {np.std(rmse_model):.4f}")

    # ---- Test 2: synthetic user that truly lies in mu + c + span(V_k) ----
    errs = []
    for _ in range(50):
        c_true = rng.uniform(-0.5, 0.5)
        x_true = rng.normal(0, 3, K)                      # moderate taste coordinates
        a_true = mu + c_true + V_k @ x_true               # ground-truth full row
        S = rng.choice(len(mu), N_SHOW, replace=False)
        pred = predict_user(S, a_true[S], lam=1e-8)       # ~no ridge: exact recovery expected
        inside = (a_true >= 1) & (a_true <= 5)            # ignore entries the clip changes
        errs.append(np.sqrt(np.mean((pred[inside] - a_true[inside]) ** 2)))
    print(f"[2] Synthetic low-rank users: mean RMSE {np.mean(errs):.2e} (should be ~0)")

    # ---- Test 3: constant rater ----
    S = rng.choice(len(mu), N_SHOW, replace=False)
    pred = predict_user(S, np.full(N_SHOW, 4.0))
    print(f"[3] Constant rater (all 4s): predictions average {pred.mean():.2f} (should be near 4)")

mass_test()

print("*************************")
#Block 8: demo, a new user enters a few ratings------------------
my_ratings = {0: 5, 10: 4, 25: 2, 100: 5, 300: 3}  # {movie column: rating}
t0 = time.perf_counter()
raw = predict_user(list(my_ratings), list(my_ratings.values()), clip=False)
ms = (time.perf_counter() - t0) * 1000
pred = np.clip(raw, 1, 5)                          # what we'd show the user
print(f"Predicted all {len(pred)} movies in {ms:.3f} ms")

reliable = np.flatnonzero(counts >= 20)            # movies with trustworthy means
unseen = np.setdiff1d(reliable, list(my_ratings))
top = unseen[np.argsort(-raw[unseen])[:10]]        # rank by RAW score (no ties)
for j in top:
    print(f"  movie column {j:>4}: predicted {pred[j]:.2f}  (raw {raw[j]:.2f})")

print("*************************")
#Block 10: plot setup and a shared evaluator
import matplotlib.pyplot as plt

FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(exist_ok=True)
TRUTH = np.where(np.isnan(visible), holdout, visible)   # every known rating per new user

def predict_baseline(S, r_S):
    """Movie mean + user offset: a_j = mu_j + mean(r_S - mu_S)."""
    return np.clip(mu + np.mean(r_S - mu[S]), 1, 5)

def split_rmse(method, n_show=10, k=K, trials=20, min_known=None, seed=0):
    """
    RMSE over `trials` random splits S|H for every user with enough ratings.
    method: "lowrank", "baseline" or "mean". Returns an array of length `trials`.
    """
    rng = np.random.default_rng(seed)
    Vk = Vt[:k].T
    min_known = n_show + 1 if min_known is None else min_known
    out = []
    for _ in range(trials):
        errs = []
        for r in TRUTH:
            known = np.flatnonzero(~np.isnan(r))
            if len(known) < min_known:
                continue
            S = rng.choice(known, n_show, replace=False)
            H = np.setdiff1d(known, S)
            if method == "lowrank":
                p = predict_user(S, r[S], V_k=Vk)
            elif method == "baseline":
                p = predict_baseline(S, r[S])
            else:
                p = mu
            errs.append(p[H] - r[H])
        out.append(np.sqrt(np.mean(np.concatenate(errs) ** 2)))
    return np.array(out)

def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=200)
    print("saved", FIG_DIR / name)


print("*************************")
#Block 11: Fig 1, scree plot of singular values
fig, ax = plt.subplots(figsize=(6, 4))
n = 50
ax.plot(range(1, n + 1), sigma[:n], "o-", ms=3)
ax.axvline(K, ls="--", c="gray", label=f"chosen k = {K}")
ax.set_xlabel("index $i$")
ax.set_ylabel(r"singular value $\sigma_i$")
ax.set_title("Singular values of the centred historical matrix")
ax.legend()
save(fig, "fig1_scree.png")


print("*************************")
#Block 12: Fig 2, RMSE vs. $k$ with error bars
ks = [1, 2, 3, 5, 8, 10, 15, 20, 30, 40]
res = [split_rmse("lowrank", k=k) for k in ks]           # 20 splits per k
m = [r.mean() for r in res]; s = [r.std() for r in res]
base, mean_only = split_rmse("baseline"), split_rmse("mean")

fig, ax = plt.subplots(figsize=(6, 4))
ax.errorbar(ks, m, yerr=s, fmt="o-", capsize=3, label="low-rank")
ax.axhline(base.mean(), c="C1", ls="--", label=f"baseline ({base.mean():.3f})")
ax.axhline(mean_only.mean(), c="C2", ls=":", label=f"movie mean ({mean_only.mean():.3f})")
ax.set_xlabel("rank $k$")
ax.set_ylabel("holdout RMSE (mean ± std, 20 splits)")
ax.set_title(r"Effect of rank $k$ ($|S| = 10$)")
ax.legend()
save(fig, "fig2_rmse_vs_k.png")

print("*************************")
#Block 13: Fig 3, RMSE vs. $|S|$ (cold start)
# Use only users with > 20 ratings, so every |S| is graded on the same people
sizes = [3, 5, 10, 15, 20]
MIN = max(sizes) + 1
n_users = sum((~np.isnan(r)).sum() >= MIN for r in TRUTH)
curves = {name: [split_rmse(name, n_show=n, min_known=MIN) for n in sizes]
          for name in ["lowrank", "baseline", "mean"]}

fig, ax = plt.subplots(figsize=(6, 4))
for name, label in [("lowrank", f"low-rank (k={K})"), ("baseline", "baseline"), ("mean", "movie mean")]:
    ax.errorbar(sizes, [r.mean() for r in curves[name]], yerr=[r.std() for r in curves[name]],
                fmt="o-", capsize=3, label=label)
ax.set_xlabel(r"ratings the model sees, $|S|$")
ax.set_ylabel("holdout RMSE")
ax.set_title(f"Cold start: more ratings, better predictions ({n_users} users)")
ax.legend()
save(fig, "fig3_rmse_vs_S.png")
print("*************************")
#Block 14: Fig 4, per-user baseline vs. low-rank
# Fixed split from evaluation_data.npz, one point per scorable user
pu_base, pu_low = [], []
for u in range(len(visible)):
    H = np.flatnonzero(hidden[u])
    if len(H) == 0:
        continue
    S = np.flatnonzero(~np.isnan(visible[u]))
    r_S, r_H = visible[u, S], holdout[u, H]
    pu_base.append(np.sqrt(np.mean((predict_baseline(S, r_S)[H] - r_H) ** 2)))
    pu_low.append(np.sqrt(np.mean((predict_user(S, r_S)[H] - r_H) ** 2)))
pu_base, pu_low = np.array(pu_base), np.array(pu_low)

fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(pu_base, pu_low, s=18, alpha=0.7)
lim = [0, max(pu_base.max(), pu_low.max()) * 1.05]
ax.plot(lim, lim, "k--", lw=1, label="$y = x$")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("baseline RMSE (per user)")
ax.set_ylabel("low-rank RMSE (per user)")
helped = (pu_low < pu_base).sum()
ax.set_title(f"Below the line = low-rank helped ({helped}/{len(pu_low)} users)")
ax.legend()
save(fig, "fig4_per_user.png")

print("*************************")
#Block 15: Fig 6, predicted vs. actual rating
# Fixed split: group every hidden prediction by its true rating 1..5
P = np.array([predict_user(np.flatnonzero(~np.isnan(r)), r[~np.isnan(r)]) for r in visible])
true_vals, pred_vals = holdout[hidden], P[hidden]
groups = [pred_vals[true_vals == v] for v in range(1, 6)]

fig, ax = plt.subplots(figsize=(6, 4))
ax.boxplot(groups, tick_labels=[f"{v}\n(n={len(g)})" for v, g in zip(range(1, 6), groups)])
ax.plot(range(1, 6), range(1, 6), "r--", lw=1, label="perfect prediction")
ax.set_xlabel("true rating")
ax.set_ylabel("predicted rating")
ax.set_title("Predictions are compressed toward the mean")
ax.legend()
save(fig, "fig6_pred_vs_true.png")

plt.show()      # opens all figures at the end