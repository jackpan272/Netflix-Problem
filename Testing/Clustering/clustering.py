#Block 1: imports and settings------------------
# Clustering / grouping users by taste
# Idea: people fall into a few "taste groups". If 10 ratings tell us which group a
# new user is in, we predict their other movies from how that group rated them.
#   Step 1: residual R_ij = rating - mu_j - b_i  (take out movie quality and harsh/soft raters)
#   Step 2: k-means on the 900 historical users, only counting movies each user rated
#   Step 3: new user -> closest group (hard) or a weighted blend of groups (soft)
import json
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent            # .../Testing/Clustering
ROOT = HERE.parent.parent                         # .../Netflix-Problem
HISTORICAL_CSV = ROOT / "Initialization" / "user_split_90_10" / "historical_ratings.csv"
EVALUATION_NPZ = ROOT / "Testing" / "evaluation_data.npz"
METHOD4_SCORES = HERE.parent / "Iterative SVD" / "results" / "scores.json"

K_GRID = [1, 2, 3, 5, 8, 12, 20, 30]   # number of groups K
ALPHA_GRID = [2.0, 10.0]               # shrinkage of group opinions toward 0
TAU_GRID = [0.5, 1.0, 2.0, 4.0]        # soft-assignment temperature
RESTARTS = 5                           # k-means restarts, keep the best one
MAX_ITER = 100

#Block 2: load $A$ (900 × 2000, NaN = unrated)------------------
A = np.loadtxt(HISTORICAL_CSV, delimiter=",", ndmin=2)
data = np.load(EVALUATION_NPZ)
visible, holdout = data["visible_ratings"], data["holdout_ratings"]
print("Historical matrix:", A.shape, f"| density {(~np.isnan(A)).mean():.2%}")

def movie_means(A):
    """mu_j = average rating of movie j (global mean if nobody rated it)."""
    observed = ~np.isnan(A)
    counts = observed.sum(axis=0)
    return np.where(counts > 0, np.nansum(A, axis=0) / np.maximum(counts, 1), np.nanmean(A))

#Block 3: residuals $R_{ij} = a_{ij} - \mu_j - b_i$------------------
def residuals(A, mu):
    """
    What's left after the baseline: did user i like movie j MORE or LESS than expected?
    Returns R (0 where unrated) and the mask M (1 where rated).
    """
    M = ~np.isnan(A)
    D = np.where(M, A - mu, 0.0)
    n = M.sum(axis=1)
    b = np.divide(D.sum(axis=1), n, out=np.zeros(len(A)), where=n > 0)   # user offset b_i
    R = np.where(M, D - b[:, None], 0.0)
    return R, M.astype(float)

#Block 4: k-means that ignores the missing entries------------------
def squared_errors(R, M, C):
    """SSE[i, k] = sum over user i's RATED movies of (R_ij - C_kj)^2."""
    return (R ** 2).sum(axis=1)[:, None] - 2.0 * R @ C.T + M @ (C ** 2).T

def masked_kmeans(R, M, K, alpha, seed=0):
    """
    Alternate:  assign each user to the group that explains them best
                group opinion C_kj = (sum of residuals) / (number of ratings + alpha)
    The "+ alpha" shrinks a group's opinion toward 0 when few members rated the movie.
    Neither step can increase  SSE + alpha * ||C||^2, so it converges.
    """
    rng = np.random.default_rng(seed)
    n_rated = M.sum(axis=1)
    candidates = np.flatnonzero(n_rated >= np.median(n_rated))   # start groups from users with many ratings
    best = None
    for _ in range(RESTARTS):
        C = R[rng.choice(candidates, size=K, replace=False)].copy()
        labels = None
        trace = []
        for _ in range(MAX_ITER):
            new_labels = squared_errors(R, M, C).argmin(axis=1)
            H = np.zeros((len(R), K))
            H[np.arange(len(R)), new_labels] = 1.0          # H[i, k] = 1 if user i is in group k
            C = (H.T @ R) / (H.T @ M + alpha)
            objective = float(squared_errors(R, M, C)[np.arange(len(R)), new_labels].sum()
                              + alpha * (C ** 2).sum())
            trace.append(objective)
            if labels is not None and np.array_equal(labels, new_labels):
                break
            labels = new_labels
        if best is None or objective < best["objective"]:
            best = {"C": C, "labels": labels, "objective": objective,
                    "sizes": np.bincount(labels, minlength=K), "trace": trace}
    return best

#Block 5: predict one new user------------------
def group_weights(S, r_S, C, sizes, mu, tau):
    """Soft weights w_k ∝ size_k * exp(-SSE_k / tau) from the user's 10 ratings."""
    e = r_S - mu[S] - np.mean(r_S - mu[S])               # their taste on the movies they rated
    sse = ((e[None, :] - C[:, S]) ** 2).sum(axis=1)       # how badly each group explains them
    logw = np.log(np.maximum(sizes, 1) / sizes.sum()) - sse / tau
    w = np.exp(logw - logw.max())
    return w / w.sum(), sse

def cluster_predictor(C, sizes, mu, mode="hard", tau=1.0):
    """
    hard: prediction = mu + b + C_k   (k = closest group)
    soft: prediction = mu + b + sum_k w_k C_k   (hedge when 10 ratings can't decide)
    """
    def predict(S, r_S):
        b = np.mean(r_S - mu[S])
        w, sse = group_weights(S, r_S, C, sizes, mu, tau)
        taste = C[np.argmin(sse)] if mode == "hard" else w @ C
        return np.clip(mu + b + taste, 1, 5)
    return predict

def predict_baseline(S, r_S, mu):
    """Movie mean + user offset: a_j = mu_j + mean(r_S - mu_S)."""
    return np.clip(mu + np.mean(r_S - mu[S]), 1, 5)

#Block 6: scoring helpers (same as iterative_svd.py)------------------
def rmse_on(vis, hid, predictor):
    """RMSE over every hidden rating, using each user's visible ratings only."""
    errs = []
    for u in range(len(vis)):
        H = np.flatnonzero(~np.isnan(hid[u]))
        if len(H) == 0:
            continue
        S = np.flatnonzero(~np.isnan(vis[u]))
        errs.append(predictor(S, vis[u, S])[H] - hid[u, H])
    return float(np.sqrt(np.mean(np.concatenate(errs) ** 2)))

def make_reveal_split(R, n_show=10, seed=0):
    """Show n_show random known ratings per user and hide the rest (like the official split)."""
    rng = np.random.default_rng(seed)
    vis, hid = np.full(R.shape, np.nan), np.full(R.shape, np.nan)
    for u in range(len(R)):
        known = np.flatnonzero(~np.isnan(R[u]))
        if len(known) == 0:
            continue
        S = rng.choice(known, size=min(n_show, len(known)), replace=False)
        vis[u, S] = R[u, S]
        H = np.setdiff1d(known, S)
        hid[u, H] = R[u, H]
    return vis, hid

def split_rmse(truth, predictor, n_show=10, trials=20, seed=0):
    """Same test as low_rank.py's split_rmse: 20 random splits S|H of every new user."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(trials):
        errs = []
        for r in truth:
            known = np.flatnonzero(~np.isnan(r))
            if len(known) < n_show + 1:
                continue
            S = rng.choice(known, n_show, replace=False)
            H = np.setdiff1d(known, S)
            errs.append(predictor(S, r[S])[H] - r[H])
        out.append(np.sqrt(np.mean(np.concatenate(errs) ** 2)))
    return np.array(out)

print("*************************")
#Block 7: tuning on held-out historical users (same split as iterative_svd.py)------------------
rng = np.random.default_rng(0)
perm = rng.permutation(len(A))
val_idx, tr_idx = perm[:len(A) // 10], perm[len(A) // 10:]
A_tr = A[tr_idx]
val_vis, val_hid = make_reveal_split(A[val_idx], seed=1)
mu_tr = movie_means(A_tr)
R_tr, M_tr = residuals(A_tr, mu_tr)

base_val = rmse_on(val_vis, val_hid, lambda S, r: predict_baseline(S, r, mu_tr))
print(f"[validation] baseline {base_val:.4f}")

rows = []
for alpha in ALPHA_GRID:
    for K in K_GRID:
        km = masked_kmeans(R_tr, M_tr, K, alpha)
        hard = rmse_on(val_vis, val_hid, cluster_predictor(km["C"], km["sizes"], mu_tr, "hard"))
        rows.append({"K": K, "alpha": alpha, "mode": "hard", "tau": None, "rmse": hard})
        soft = []
        for tau in TAU_GRID:
            s = rmse_on(val_vis, val_hid, cluster_predictor(km["C"], km["sizes"], mu_tr, "soft", tau))
            rows.append({"K": K, "alpha": alpha, "mode": "soft", "tau": tau, "rmse": s})
            soft.append(s)
        sizes = sorted(km["sizes"].tolist(), reverse=True)[:6]
        print(f"[validation] alpha={alpha:>4} K={K:>2}  hard {hard:.4f}  "
              f"soft(best tau) {min(soft):.4f}  sizes {sizes}", flush=True)

best_hard = min((r for r in rows if r["mode"] == "hard"), key=lambda r: r["rmse"])
best_soft = min((r for r in rows if r["mode"] == "soft"), key=lambda r: r["rmse"])
print("Chosen  hard:", best_hard)
print("Chosen  soft:", best_soft)

print("*************************")
#Block 8: final fit on all 900 historical users, test on the new users------------------
mu = movie_means(A)
R, M = residuals(A, mu)
t0 = time.perf_counter()
km_h = masked_kmeans(R, M, best_hard["K"], best_hard["alpha"])
km_s = masked_kmeans(R, M, best_soft["K"], best_soft["alpha"])
fit_seconds = time.perf_counter() - t0

methods = {
    "Baseline (movie mean + user offset)": lambda S, r: predict_baseline(S, r, mu),
    f"Clustering, hard (K={best_hard['K']}, alpha {best_hard['alpha']:g})":
        cluster_predictor(km_h["C"], km_h["sizes"], mu, "hard"),
    f"Clustering, soft (K={best_soft['K']}, alpha {best_soft['alpha']:g}, tau {best_soft['tau']:g})":
        cluster_predictor(km_s["C"], km_s["sizes"], mu, "soft", best_soft["tau"]),
}
TRUTH = np.where(np.isnan(visible), holdout, visible)   # every known rating per new user
scores = {}
for name, p in methods.items():
    official = rmse_on(visible, holdout, p)
    splits = split_rmse(TRUTH, p)
    scores[name] = {"official_split_rmse": official,
                    "random_splits_mean": float(splits.mean()),
                    "random_splits_std": float(splits.std())}
    print(f"{name:<62} official {official:.4f} | 20 splits {splits.mean():.4f} ± {splits.std():.4f}")

(HERE / "results").mkdir(exist_ok=True)
with open(HERE / "results" / "scores.json", "w") as f:
    json.dump(scores, f, indent=2)

print("Group sizes (soft model):", sorted(km_s["sizes"].tolist(), reverse=True))
print(f"k-means objective {km_s['trace'][0]:.0f} -> {km_s['trace'][-1]:.0f} in {len(km_s['trace'])} iterations")

S = np.flatnonzero(~np.isnan(visible[0]))
p = list(methods.values())[2]
t0 = time.perf_counter()
for _ in range(1000):
    p(S, visible[0, S])
ms = time.perf_counter() - t0                      # 1000 calls, so seconds = ms per call
print(f"Fit {fit_seconds:.1f}s | one new user {ms:.3f} ms")

print("*************************")
#Block 9: plot setup------------------
import matplotlib.pyplot as plt

FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(exist_ok=True)

def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=200)
    print("saved", FIG_DIR / name)

#Block 10: Fig 1, hard vs soft assignment as K grows (validation users)------------------
alpha = best_soft["alpha"]
hard_line = [next(r["rmse"] for r in rows if r["K"] == K and r["alpha"] == alpha and r["mode"] == "hard")
             for K in K_GRID]
soft_line = [min(r["rmse"] for r in rows if r["K"] == K and r["alpha"] == alpha and r["mode"] == "soft")
             for K in K_GRID]
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(K_GRID, hard_line, "o--", ms=4, label="hard: join the closest group")
ax.plot(K_GRID, soft_line, "o-", ms=4, label="soft: weighted blend of groups")
ax.axhline(base_val, c="gray", ls=":", label=f"baseline ({base_val:.3f})")
ax.set_xscale("log")
ax.set_xticks(K_GRID)
ax.set_xticklabels(K_GRID)
ax.set_xlabel("number of groups K")
ax.set_ylabel("validation RMSE (hidden ratings)")
ax.set_title("10 ratings can't pick 1 of many groups; soft hedges")
ax.legend(fontsize=8)
save(fig, "m6_hard_vs_soft.png")

print("*************************")
#Block 11: Fig 2, how sure are we which group a new user is in?------------------
conf = []
for u in range(len(visible)):
    S = np.flatnonzero(~np.isnan(visible[u]))
    w, _ = group_weights(S, visible[u, S], km_s["C"], km_s["sizes"], mu, best_soft["tau"])
    conf.append(w.max())                          # near 1 = clearly one group
conf = np.array(conf)
K_s = best_soft["K"]
print(f"Confidence: < 0.65 for {(conf < 0.65).sum()} users, > 0.9 for {(conf > 0.9).sum()}, "
      f"median {np.median(conf):.2f}")

fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(conf, bins=np.linspace(1 / K_s, 1, 11), edgecolor="white")
ax.set_xlabel(f"weight on the most likely group (K = {K_s}; {1 / K_s:.2f} = coin flip)")
ax.set_ylabel("number of new users")
ax.set_title(f"{(conf < 0.65).sum()} of {len(conf)} new users are close to a coin flip")
save(fig, "m6_assignment_confidence.png")

print("*************************")
#Block 12: Fig 3, every method on the same test------------------
# needs the iterative SVD scores, so run iterative_svd.py first
if METHOD4_SCORES.exists():
    table = json.loads(METHOD4_SCORES.read_text())
    table.update({k: v for k, v in scores.items() if not k.startswith("Baseline")})
    names = list(table)[::-1]                     # baseline ends up on top
    y = np.arange(len(names))
    means = [table[n]["random_splits_mean"] for n in names]
    stds = [table[n]["random_splits_std"] for n in names]
    offi = [table[n]["official_split_rmse"] for n in names]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.errorbar(means, y, xerr=stds, fmt="o", capsize=3, label="mean over 20 random splits (± std)")
    ax.plot(offi, y, "D", mfc="white", ls="none", label="official split (68 users, 2,767 ratings)")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("RMSE on new users' hidden ratings (lower is better)")
    ax.set_title("All methods, same users, same 10 revealed ratings")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.4, -0.15), ncol=2)
    save(fig, "comparison_all_methods.png")
else:
    print("Skipping the comparison chart: run iterative_svd.py first.")

plt.show()      # opens all figures at the end
