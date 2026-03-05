# Constraint Solver Identifiability Proof: Rule 150

## Overview

Proves that the hidden pattern outputs are uniquely determined by the
visible constraints in the multi-step rollout. For Rule 150 (pure XOR),
the evolution at every timestep is linear over GF(2), so the constraints
form a linear system solvable via Gaussian elimination.

This is not a learning baseline — it is a proof that the information
necessary to determine the hidden rule exists in the constraints.

## Results

### Hidden Pattern: [2]

| Timesteps | Unique Solution Rate | Correct Rate | Mean Hidden | Mean Constraints | Mean Rank |
|-----------|---------------------|--------------|-------------|-----------------|-----------|
| 1 | 0.0% | 0.0% | 12.5 | 0.0 | 0.0 |
| 2 | 100.0% | 100.0% | 12.5 | 31.4 | 12.5 |
| 3 | 100.0% | 100.0% | 12.5 | 58.8 | 12.5 |
| 4 | 100.0% | 100.0% | 12.5 | 101.2 | 12.5 |

### Hidden Pattern: [5]

| Timesteps | Unique Solution Rate | Correct Rate | Mean Hidden | Mean Constraints | Mean Rank |
|-----------|---------------------|--------------|-------------|-----------------|-----------|
| 1 | 0.0% | 0.0% | 12.5 | 0.0 | 0.0 |
| 2 | 100.0% | 100.0% | 12.5 | 31.3 | 12.5 |
| 3 | 100.0% | 100.0% | 12.5 | 58.8 | 12.5 |
| 4 | 100.0% | 100.0% | 12.5 | 101.0 | 12.5 |

## Interpretation

With 1 timestep, there are no downstream constraints and identifiability is 0%.
With ≥2 timesteps, the GF(2) constraint system has a unique solution for
100% of samples. This proves the hidden pattern outputs are uniquely
identifiable from the visible data — the information exists in the constraints.

The transformer reaches the same answer through learned parity computation
(XOR polynomial with zero fitting error), not through explicit constraint solving.
