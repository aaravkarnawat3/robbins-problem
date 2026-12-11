# Robbins' problem: threshold rules

Numerical experiments on **Robbins' problem of optimal stopping**.

You observe `X_1, ..., X_n`, independent and uniform on [0, 1], one at a time. You must stop on one of them and cannot go back. The goal is to minimize the **expected rank** of the value you stop on, where rank 1 is the smallest of all `n` values. The limit of the optimal expected rank as `n` grows is an open problem.

This repo studies **threshold rules**: stop at the first step `i` with `X_i <= t_i` (with `t_n = 1`, so you always stop by the end).

- **Memoryless rules** use a threshold `t_i` that depends only on the step.
- **Rules with memory** also look at the minimum seen so far. They use a cutoff `r_i` when `X_i` is a new minimum and a cutoff `s_i` otherwise.

## Results

| n  | memoryless (exact) | with min-so-far | improvement       |
|----|--------------------|-----------------|-------------------|
| 20 | 1.9890             | 1.9808          | 0.0079 ± 0.0009   |
| 50 | 2.1482             | 2.1427          | 0.0055 ± 0.0012   |

- The memoryless values are exact (from a closed-form expected rank), and a Monte Carlo simulation with 10^6 sequences agrees within error.
- The "with min-so-far" values are Monte Carlo. The cutoffs are fit on one sample of 2 million sequences and evaluated on a **fresh** sample of 2 million. Errors are 95% confidence intervals on the paired difference.
- A single backward pass over the thresholds is not enough (1.9949 for n = 20, 2.1544 for n = 50). It takes about 8 repeated sweeps to converge.
- Sanity check: for n = 2 the code gives threshold 0.5 and expected rank 1.25, the known answer.

Memoryless values for other `n` (exact):

| n | 1 | 2 | 3 | 4 | 5 | 10 | 20 | 30 | 50 |
|---|---|---|---|---|---|----|----|----|----|
| E[rank] | 1.0000 | 1.2500 | 1.4009 | 1.5065 | 1.5861 | 1.8109 | 1.9890 | 2.0696 | 2.1482 |

## Method

**Memoryless (`memoryless.py`).** The expected rank of a threshold rule has an exact formula. It is the probability of reaching each step, times the expected cost of stopping there. The cost counts the chosen value itself, the later values expected to land below it, and the earlier rejected values that end up below it. The thresholds are optimized by coordinate descent. Going backward from the last step, each `t_i` is optimized by golden-section search with the others held fixed, and the sweep repeats until the value stops improving.

**With memory (`with_memory.py`).** Adding the running minimum breaks the closed form, so the rule is fit on simulated data. For each step, going backward, it picks the cutoff that minimizes the average cost, given the other cutoffs. It does this separately for new minimums (`r_i`) and non-minimums (`s_i`), and repeats until convergence. The fitted rule is then tested on new random sequences to avoid overfitting.

## Usage

Requires Python 3 and NumPy.

```bash
python3 memoryless.py        # best memoryless rule, exact formula (~5 s)
python3 with_memory.py       # adds min-so-far, by simulation (~3 min, ~5 GB RAM)
python3 with_memory.py 20    # a single n (e.g. 20)
```

The simulation uses 2 million sequences per sample, which is where the memory use comes from. Lower `N` in `run()` in `with_memory.py` if you are short on RAM.

## Files

| File | Contents |
|------|----------|
| `memoryless.py` | Exact expected rank and threshold optimizer; also writes `thresholds_n20.txt` and `thresholds_n50.txt` |
| `with_memory.py` | Simulation-based fit of the min-so-far rule; also writes `memory_cutoffs_n20.txt` and `memory_cutoffs_n50.txt` |
| `results_memoryless.txt` | Output of `memoryless.py` |
| `results_with_memory.txt` | Output of `with_memory.py` |
| `thresholds_n20.txt`, `thresholds_n50.txt` | Optimal memoryless thresholds `t_i`, one per line |
| `memory_cutoffs_n20.txt`, `memory_cutoffs_n50.txt` | Columns `t r s` for each step `i` |
