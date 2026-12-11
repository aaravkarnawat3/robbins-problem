# Robbins' problem - best memoryless threshold rule
# stop at first i with X_i <= t[i], t[n-1] = 1
import numpy as np


def exp_rank(t):
    n = len(t)
    reach = np.concatenate(([1.0], np.cumprod(1 - t[:-1])))   # P(get to step i)
    after = n - 1 - np.arange(n)
    cost = t + after * t**2 / 2

    # earlier rejected values that end up below the chosen one
    for i in range(1, n):
        d = np.maximum(t[i] - t[:i], 0)
        cost[i] += np.sum(d**2 / (2 * (1 - t[:i])))
    return np.sum(reach * cost)


def golden(f, a, b, tol=1e-12):
    g = (5**0.5 - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return (a + b) / 2


def best_thresholds(n, sweeps=1000):
    t = np.zeros(n)
    t[-1] = 1
    val = exp_rank(t)
    for k in range(sweeps):
        old = val
        # go backwards, fix everything except t[i]
        for i in range(n - 2, -1, -1):
            def f(x):
                t[i] = x
                return exp_rank(t)
            t[i] = golden(f, 0, 1 - 1e-9)
        val = exp_rank(t)
        if old - val < 1e-13:
            break
    return t, val, k + 1


def simulate(t, N=10**6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((N, len(t)))
    stop = np.argmax(X <= t, axis=1)
    x = X[np.arange(N), stop]
    r = 1 + np.sum(X < x[:, None], axis=1)
    return r.mean(), 1.96 * r.std() / np.sqrt(N)


if __name__ == "__main__":
    t, v, _ = best_thresholds(2)
    print("n=2:", round(t[0], 6), round(v, 6), "(should be 0.5, 1.25)\n")

    print(" n    E[rank]    sweeps   sim")
    for n in [1, 2, 3, 4, 5, 10, 20, 30, 50]:
        t, v, k = best_thresholds(n)
        m, ci = simulate(t, seed=n)
        print(f"{n:2d}   {v:.6f}   {k:4d}    {m:.4f} +- {ci:.4f}")
        if n in (20, 50):
            np.savetxt(f"thresholds_n{n}.txt", t, fmt="%.10f")

    # one backward pass only, for comparison
    for n in (20, 50):
        print(f"\nn={n}, single backward pass: {best_thresholds(n, sweeps=1)[1]:.6f}")
