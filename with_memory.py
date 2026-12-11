# Robbins' problem - add one memory variable (min so far)
# accept X_i if X_i <= r[i] when it's a new min, X_i <= s[i] otherwise
# fit on one simulated sample, test on a fresh one
import sys
import numpy as np
from memoryless import best_thresholds


def sample(n, N, seed):
    rng = np.random.default_rng(seed)
    X = rng.random((N, n))
    m = np.full((N, n), np.inf)
    m[:, 1:] = np.minimum.accumulate(X, axis=1)[:, :-1]
    rec = X < m
    below = np.zeros((N, n))
    for i in range(1, n):
        below[:, i] = np.sum(X[:, :i] < X[:, [i]], axis=1)
    # cost of stopping at i: 1 + earlier smaller + expected later smaller
    cost = 1 + below + (n - 1 - np.arange(n)) * X
    return X, rec, cost


def accepts(X, rec, r, s):
    a = np.where(rec, X <= r, X <= s)
    a[:, -1] = True
    return a


def run_rule(X, rec, cost, r, s):
    first = np.argmax(accepts(X, rec, r, s), axis=1)
    return cost[np.arange(len(X)), first]


def cut(x, S, C):
    # best c: accept x <= c (pay S), reject the rest (pay C)
    if len(x) == 0:
        return None
    o = np.argsort(x)
    x = x[o]
    tot = np.concatenate(([0], np.cumsum(S[o] - C[o])))
    k = np.argmin(tot)
    if k == 0:
        return 0.0
    if k == len(x):
        return 1.0
    return (x[k - 1] + x[k]) / 2


def fit(X, rec, cost, t0, memory=True):
    N, n = X.shape
    r, s = t0.copy(), t0.copy()
    prev = np.inf
    for sweep in range(200):
        a = accepts(X, rec, r, s)
        alive = np.ones((N, n), dtype=bool)
        alive[:, 1:] = np.cumprod(~a[:, :-1], axis=1).astype(bool)

        C = cost[:, -1].copy()   # cost if we keep going from step i+1
        for i in range(n - 2, -1, -1):
            S = cost[:, i]
            if memory:
                for mask, arr in [(alive[:, i] & rec[:, i], r), (alive[:, i] & ~rec[:, i], s)]:
                    c = cut(X[mask, i], S[mask], C[mask])
                    if c is not None:
                        arr[i] = c
            else:
                m = alive[:, i]
                c = cut(X[m, i], S[m], C[m])
                if c is not None:
                    r[i] = s[i] = c
            stop = np.where(rec[:, i], X[:, i] <= r[i], X[:, i] <= s[i])
            C = np.where(stop, S, C)

        val = C.mean()
        print(f"   sweep {sweep + 1}: {val:.6f}")
        if prev - val < 1e-9:
            break
        prev = val
    return r, s


def run(n, N=2_000_000):
    print(f"\nn = {n}")
    t, v, _ = best_thresholds(n)
    print(f"  memoryless (exact): {v:.6f}")

    X, rec, cost = sample(n, N, 1000 + n)
    print("  memoryless fit on sample (sanity check):")
    fit(X, rec, cost, t, memory=False)
    print("  with min-so-far:")
    r, s = fit(X, rec, cost, t)
    del X, rec, cost

    X, rec, cost = sample(n, N, 2000 + n)
    a = run_rule(X, rec, cost, t, t)
    b = run_rule(X, rec, cost, r, s)
    d = a - b
    ci = 1.96 * d.std() / np.sqrt(N)
    print(f"\n  test set ({N} new sequences)")
    print(f"  memoryless : {a.mean():.4f} +- {1.96 * a.std() / np.sqrt(N):.4f}")
    print(f"  with memory: {b.mean():.4f}")
    print(f"  improvement: {d.mean():.4f} +- {ci:.4f}")

    print("\n  step   t       r       s")
    for i in range(n - 1):
        print(f"  {i + 1:3d}  {t[i]:.4f}  {r[i]:.4f}  {s[i]:.4f}")
    np.savetxt(f"memory_cutoffs_n{n}.txt", np.column_stack([t, r, s]),
               fmt="%.6f", header="t r s")
    return v, b.mean(), d.mean(), ci


if __name__ == "__main__":
    ns = [int(x) for x in sys.argv[1:]] or [20, 50]
    res = [(n, *run(n)) for n in ns]
    print("\n n   memoryless   memory   improvement")
    for n, v, b, d, ci in res:
        print(f"{n:2d}   {v:.4f}       {b:.4f}   {d:.4f} +- {ci:.4f}")
