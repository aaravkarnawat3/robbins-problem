Robbins' problem: threshold rules

needs numpy

  python3 memoryless.py     # best memoryless rule, exact formula (~5s)
  python3 with_memory.py    # adds min-so-far, simulation (~3 min, ~5GB RAM)
  python3 with_memory.py 20 # just n=20

results
  n=20  memoryless 1.9890   with min-so-far 1.9808  (better by 0.0079 +- 0.0009)
  n=50  memoryless 2.1482   with min-so-far 2.1427  (better by 0.0055 +- 0.0012)

one backward pass alone gives 1.9949 / 2.1544, need to repeat sweeps (~8)
