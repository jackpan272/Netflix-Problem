#Block 1: imports and settings------------------
# Iterative SVD / matrix completion (handle the NaNs properly)
# The fill-once SVD method (low_rank.py) fills every unrated entry with the movie mean once and takes one SVD.
# ~98% of the matrix is unrated, so that SVD mostly fits our own guesses.
# Here we only trust the real ratings: refill the unrated entries with the low-rank
# guess, keep the real ratings fixed, take the SVD again, and repeat.
#   Z_{t+1} = P_Omega(A_c) + P_Omega^perp( SVD_k(Z_t) )     <- fixed-point iteration
# Iteration 0 of this loop is exactly the fill-once SVD.
import json
import time
from pathlib import Path
import numpy as np
from sklearn.utils.extmath import randomized_svd

HERE = Path(__file__).resolve().parent            # .../Testing/Iterative SVD
ROOT = HERE.parent.parent                         # .../Netflix-Problem
HISTORICAL_CSV = ROOT / "Initialization" / "user_split_90_10" / "historical_ratings.csv"
EVALUATION_NPZ = ROOT / "Testing" / "evaluation_data.npz"

TOL = 1e-4          # stop when the filled matrix changes by less than 0.01%
MAX_ITER = 300      # hard cap on iterations
RIDGES = [0.3, 1, 3, 10]                   # ridge penalty in the new-user solve
RANKS = [1, 2, 3, 5, 8, 10, 15, 20, 30, 40]  # k values for fill once (cheap)
HARD_RANKS = [5, 10, 20, 40]               # k values for iterative SVD (slow, so fewer)
SOFT_LAMBDAS = [5, 10, 15, 20, 30]         # shrinkage amounts for soft-impute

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

#Block 3: three ways to get the taste directions $V_k$------------------
def top_k(Z, k):
    """Top-k right singular vectors (2000 x k) and the top-k singular values."""
    _, s, Vt = randomized_svd(Z, k, n_iter=7, random_state=0)
    return Vt.T, s

def fill_once(A_c, observed, k):
    """Fill once (low_rank.py): unrated -> 0 (= the movie mean after centring), one SVD."""
    return top_k(np.where(observed, A_c, 0.0), k)

def iterative_svd(A_c, observed, k, snapshots=()):
    """
    Iterative SVD (hard-impute). Each loop:
        L = best rank-k approximation of Z          (SVD)
        Z = real ratings where rated, L where unrated
    snapshots = iteration numbers where we save V_k (for the overfitting plot)
    """
    Z = np.where(observed, A_c, 0.0)              # iteration 0 = the fill-once matrix
    history, saved = [], {}
    if 0 in snapshots:
        saved[0] = top_k(Z, k)[0]
    for t in range(1, MAX_ITER + 1):
        U, s, Vt = randomized_svd(Z, k, n_iter=7, random_state=0)
        L = (U * s) @ Vt
        Z_new = np.where(observed, A_c, L)        # refill ONLY the unrated entries
        change = np.linalg.norm(Z_new - Z) / np.linalg.norm(Z)
        fit = np.sqrt(np.mean((L[observed] - A_c[observed]) ** 2))   # error on the known ratings
        history.append({"iteration": t, "relative_change": float(change),
                        "train_rmse_observed": float(fit)})
        Z = Z_new
        if t in snapshots:
            saved[t] = top_k(Z, k)[0]
        if change < TOL:
            break
    V, s = top_k(Z, k)
    return V, s, history, saved

def soft_impute(A_c, observed, lam_sv, rank_cap=80):
    """
    Soft-impute. Same loop, but every iteration also SHRINKS the
    singular values: sigma_i -> max(sigma_i - lam_sv, 0).
    Weak taste directions get switched off, strong ones get pulled in,
    so the filled-in values can't drift to extremes (regularization).
    """
    Z = np.where(observed, A_c, 0.0)
    history = []
    for t in range(1, MAX_ITER + 1):
        U, s, Vt = randomized_svd(Z, rank_cap, n_iter=5, random_state=0)
        s_shr = np.maximum(s - lam_sv, 0.0)
        r = int((s_shr > 0).sum())                # how many directions survive
        L = (U[:, :r] * s_shr[:r]) @ Vt[:r]
        Z_new = np.where(observed, A_c, L)
        change = np.linalg.norm(Z_new - Z) / max(np.linalg.norm(Z), 1e-12)
        fit = np.sqrt(np.mean((L[observed] - A_c[observed]) ** 2))
        history.append({"iteration": t, "relative_change": float(change),
                        "train_rmse_observed": float(fit), "rank": r})
        Z = Z_new
        if change < TOL:
            break
    U, s, Vt = randomized_svd(Z, rank_cap, n_iter=5, random_state=0)
    s_shr = np.maximum(s - lam_sv, 0.0)
    r = int((s_shr > 0).sum())
    return Vt[:r].T, s_shr[:r], history

#Block 4: predict one new user (same as low_rank.py)------------------
def predict_user(S, r_S, V, mu, lam=1.0):
    """
    S = the movies the user rated, r_S = their ratings.
    Model on S:  r_S ≈ mu_S + c + V_S x
        B = [1 | V[S, :]],  b = r_S - mu_S
        z_hat = (B^T B + lam I)^{-1} B^T b,  z_hat = (c, x_hat)
    then predict every movie: mu + c + V x_hat, clipped to [1, 5]
    """
    B = np.column_stack([np.ones(len(S)), V[S, :]])
    b = r_S - mu[S]
    z = np.linalg.solve(B.T @ B + lam * np.eye(B.shape[1]), B.T @ b)
    return np.clip(mu + z[0] + V @ z[1:], 1, 5)

def predict_baseline(S, r_S, mu):
    """Movie mean + user offset: a_j = mu_j + mean(r_S - mu_S)."""
    return np.clip(mu + np.mean(r_S - mu[S]), 1, 5)

#Block 5: scoring helpers------------------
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
#Block 6: tuning on held-out historical users------------------
# We pick k, lambda and the ridge WITHOUT looking at the new users:
# hide 90 of the 900 historical users, show 10 of their ratings, grade the rest.
rng = np.random.default_rng(0)
perm = rng.permutation(len(A))
val_idx, tr_idx = perm[:len(A) // 10], perm[len(A) // 10:]
A_tr = A[tr_idx]
val_vis, val_hid = make_reveal_split(A[val_idx], seed=1)
mu_tr = movie_means(A_tr)
obs_tr = ~np.isnan(A_tr)
Ac_tr = np.where(obs_tr, A_tr - mu_tr, 0.0)

def score_ridges(V):
    """Validation RMSE of one set of taste directions, for every ridge value."""
    return {lam: rmse_on(val_vis, val_hid, lambda S, r: predict_user(S, r, V, mu_tr, lam))
            for lam in RIDGES}

base_val = rmse_on(val_vis, val_hid, lambda S, r: predict_baseline(S, r, mu_tr))
print(f"[validation] baseline {base_val:.4f}")

rows3, rows4a, rows4b = [], [], []
for k in RANKS:                                   # fill once
    V, _ = fill_once(Ac_tr, obs_tr, k)
    for lam, score in score_ridges(V).items():
        rows3.append({"k": k, "ridge": lam, "rmse": score})
for k in HARD_RANKS:                              # iterative SVD
    V, _, hist, _ = iterative_svd(Ac_tr, obs_tr, k)
    for lam, score in score_ridges(V).items():
        rows4a.append({"k": k, "ridge": lam, "rmse": score, "iterations": len(hist)})
    best = min(r["rmse"] for r in rows4a if r["k"] == k)
    print(f"[validation] iterative SVD k={k}: best {best:.4f} ({len(hist)} iterations)", flush=True)
for lam_sv in SOFT_LAMBDAS:                       # soft-impute
    V, s, hist = soft_impute(Ac_tr, obs_tr, lam_sv)
    for lam, score in score_ridges(V).items():
        rows4b.append({"lambda_sv": lam_sv, "ridge": lam, "rmse": score,
                       "rank": len(s), "iterations": len(hist)})
    best = min(r["rmse"] for r in rows4b if r["lambda_sv"] == lam_sv)
    print(f"[validation] soft-impute lambda={lam_sv}: best {best:.4f}"
          f" (rank {len(s)}, {len(hist)} iterations)", flush=True)

b3 = min(rows3, key=lambda r: r["rmse"])
b4a = min(rows4a, key=lambda r: r["rmse"])
b4b = min(rows4b, key=lambda r: r["rmse"])
print("Chosen  fill once:", b3)
print("Chosen  iterative SVD:", b4a)
print("Chosen  soft-impute:", b4b)

print("*************************")
#Block 7: final models on all 900 historical users, test on the new users------------------
mu = movie_means(A)
obs = ~np.isnan(A)
A_c = np.where(obs, A - mu, 0.0)
SNAPSHOTS = [0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 300]

V3_group, _ = fill_once(A_c, obs, 10)                 # the setting used in low_rank.py
V3_tuned, _ = fill_once(A_c, obs, b3["k"])
V4a, s4a, hist4a, saved = iterative_svd(A_c, obs, b4a["k"], snapshots=set(SNAPSHOTS))
t0 = time.perf_counter()
V4b, s4b, hist4b = soft_impute(A_c, obs, b4b["lambda_sv"])
fit_seconds = time.perf_counter() - t0

methods = {
    "Baseline (movie mean + user offset)":
        lambda S, r: predict_baseline(S, r, mu),
    "SVD, fill once (group setting k=10, ridge 1)":
        lambda S, r: predict_user(S, r, V3_group, mu, 1.0),
    f"SVD, fill once (tuned k={b3['k']}, ridge {b3['ridge']})":
        lambda S, r: predict_user(S, r, V3_tuned, mu, b3["ridge"]),
    f"Iterative SVD (k={b4a['k']}, ridge {b4a['ridge']})":
        lambda S, r: predict_user(S, r, V4a, mu, b4a["ridge"]),
    f"Soft-impute (lambda={b4b['lambda_sv']}, ridge {b4b['ridge']})":
        lambda S, r: predict_user(S, r, V4b, mu, b4b["ridge"]),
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

# save the scores so the clustering script can put every method on one chart
(HERE / "results").mkdir(exist_ok=True)
with open(HERE / "results" / "scores.json", "w") as f:
    json.dump(scores, f, indent=2)

print("*************************")
#Block 8: speed, a new user is still instant------------------
S = np.flatnonzero(~np.isnan(visible[0]))
t0 = time.perf_counter()
for _ in range(1000):
    predict_user(S, visible[0, S], V4b, mu, b4b["ridge"])
ms = time.perf_counter() - t0                      # 1000 calls, so seconds = ms per call
print(f"Soft-impute fit: {fit_seconds:.1f}s ({len(hist4b)} iterations) | one new user: {ms:.3f} ms")

print("*************************")
#Block 9: plot setup------------------
import matplotlib.pyplot as plt

FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(exist_ok=True)

def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=200)
    print("saved", FIG_DIR / name)

#Block 10: Fig 1, overfitting of plain iterative SVD------------------
# left: error on the ratings it was GIVEN keeps dropping
# right: error on the new users' HIDDEN ratings barely moves
its = [h["iteration"] for h in hist4a]
train = [h["train_rmse_observed"] for h in hist4a]
hidden_by_it = {t: rmse_on(visible, holdout, lambda S, r, V=V: predict_user(S, r, V, mu, b4a["ridge"]))
                for t, V in sorted(saved.items())}
xs = sorted(hidden_by_it)
span = max(hidden_by_it.values()) - min(hidden_by_it.values())
print(f"Known-rating RMSE {train[0]:.3f} -> {train[-1]:.3f} | hidden-rating RMSE range {span:.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.plot(its, train)
ax1.set_xscale("log")
ax1.set_xlabel("iteration")
ax1.set_ylabel("RMSE on the KNOWN ratings")
ax1.set_title(f"Fits what it sees: {train[0]:.2f} → {train[-1]:.2f}")
ax2.plot([max(x, 0.7) for x in xs], [hidden_by_it[x] for x in xs], "o-", ms=4)
ax2.set_xscale("log")
ax2.set_xticks([0.7, 1, 10, 100])
ax2.set_xticklabels(["0", "1", "10", "100"])
ax2.set_ylim(hidden_by_it[0] - 0.01, hidden_by_it[0] + 0.01)   # ±0.01 so a tiny change looks tiny
ax2.set_xlabel("iteration (0 = fill once, the SVD method)")
ax2.set_ylabel("RMSE on new users' HIDDEN ratings")
ax2.set_title(f"...but hidden error barely moves (range {span:.4f})")
fig.suptitle(f"Iterative SVD (k = {b4a['k']}): overfitting")
save(fig, "m4_overfitting.png")

print("*************************")
#Block 11: Fig 2, shrinkage makes the loop converge faster------------------
fig, ax = plt.subplots(figsize=(6, 4))
change = [h["relative_change"] for h in hist4a]
ax.plot(range(1, len(change) + 1), change, label=f"iterative SVD, no shrinkage ({len(change)} its)")
for lam_sv, ls in [(5, "--"), (15, "-."), (30, ":")]:
    change = [h["relative_change"] for h in soft_impute(A_c, obs, lam_sv)[2]]
    ax.plot(range(1, len(change) + 1), change, ls=ls,
            label=f"soft-impute, lambda = {lam_sv} ({len(change)} its)")
ax.axhline(TOL, c="gray", lw=1, ls=":")
ax.set_yscale("log")
ax.set_xlabel("iteration")
ax.set_ylabel(r"relative change $\|Z_{t+1}-Z_t\|_F / \|Z_t\|_F$")
ax.set_title("More shrinkage = faster convergence")
ax.legend(fontsize=8)
save(fig, "m4_convergence.png")

plt.show()      # opens all figures at the end
