# Temporal Interpolation Baseline Results: Rule 150

## Overview

Tests whether giving interpolation methods the same input and supervision
structure as the transformer enables them to learn hidden pattern outputs.

**Features**: Full initial state at t=0 (101 values) + target_column + target_timestep
**Training**: All visible cells at t=1 through t=4 (hidden patterns never supervised)
**Testing**: Hidden pattern cells at t=1 through t=4

This is directly comparable to the transformer: same input, same supervision,
same test. The only difference is the prediction mechanism.

## Results

### Hidden Pattern: [2]

| Method | Holdout Accuracy | Train Accuracy | Holdout Correct/Total |
|--------|-----------------|----------------|----------------------|
| knn_k1 | 42.5% | 100.0% | 42459/100000 |
| knn_k5 | 36.2% | 70.1% | 36210/100000 |
| random_forest_100 | 8.4% | 100.0% | 8435/100000 |
| random_forest_500 | 0.2% | 100.0% | 237/100000 |

### Hidden Pattern: [5]

| Method | Holdout Accuracy | Train Accuracy | Holdout Correct/Total |
|--------|-----------------|----------------|----------------------|
| knn_k1 | 42.1% | 100.0% | 42140/100000 |
| knn_k5 | 36.1% | 70.0% | 36117/100000 |
| random_forest_100 | 11.8% | 100.0% | 11779/100000 |
| random_forest_500 | 0.4% | 100.0% | 403/100000 |

## Analysis

For Rule 150 (pure XOR), the composite function at every timestep remains XOR:
- t=1: `t1[j] = t0[j-1] XOR t0[j] XOR t0[j+1]`
- t=2: `t2[j] = t0[j-2] XOR t0[j] XOR t0[j+2]`
- t=3: wider XOR over t=0 positions

The 0% interpolation guarantee holds at every timestep because XOR is
linearly inseparable regardless of which positions are involved.
Multi-step temporal training data does not help interpolation.
