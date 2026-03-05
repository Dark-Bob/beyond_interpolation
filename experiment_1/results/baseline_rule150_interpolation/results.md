# Interpolation Baseline Results: Rule 150

## Overview

This experiment tests whether interpolation methods can learn Rule 150 holdout patterns.
Rule 150 is **pure 3-way XOR**: `output = left XOR center XOR right`

**Why Rule 150 is the hardest case:**
- No shortcuts exist (unlike Rule 30 which has `left XOR (center OR right)`)
- Every input bit matters equally
- Linearly inseparable - cannot be solved by any single-layer network
- XOR is the canonical example of a function that requires nonlinear computation

## Methodology

### Data Setup
- Train on all patterns EXCEPT the holdout pattern (same as transformer training)
- Test on all patterns, measure accuracy separately on holdout vs visible
- Only test models where transformer achieved ≥95% holdout accuracy

### Interpolation Methods

**KNN (K-Nearest Neighbors)**:
- For each test point, find k nearest training points
- Predict by majority vote
- Tested k=1, 3, 5, 11, 21

**GP (Gaussian Process with Exponential Hamming Kernel)**:
- Probabilistic method with principled uncertainty quantification
- For binary inputs {0,1}^n, RBF kernel equals exponential Hamming kernel:
  - `K(x,y) = exp(-||x-y||^2 / 2s^2) = exp(-Hamming(x,y) / 2s^2)`
  - Hamming distance is the natural metric for discrete binary data
- Tested length_scale=0.1, 1.0, 10.0 (fixed, to force actual interpolation)

**RBF SVM (Support Vector Machine with Exponential Hamming Kernel)**:
- Nonlinear classifier that can learn complex decision boundaries
- Same exponential Hamming kernel as GP, but optimises a max-margin objective
- Can separate classes that are not linearly separable in input space
- Tested C=1, 10, 100 with gamma='scale'

**Random Forest**:
- Ensemble of 100 decision trees
- Captures nonlinear interactions between features
- No distance metric assumption -- purely combinatorial

### Feature Spaces Tested

1. **Input Space**: Raw 3-bit neighborhood vectors [left, center, right]
2. **Embedding Space**: Single position's pre-transformer embedding (64-dim)
3. **Hidden States**: Single position's post-transformer representation (64-dim)
4. **Neighborhood Embedding**: Concatenated neighborhood embeddings (3×64=192-dim for radius 1)
5. **Neighborhood Hidden States**: Concatenated neighborhood hidden states (3×64=192-dim for radius 1)

## Summary Results

### Input Space (The Critical Test)

| Model | gp_ls0.1 | gp_ls1.0 | gp_ls10.0 | knn_k1 | knn_k11 | knn_k21 | knn_k3 | knn_k5 | random_forest_100 | rbf_svm_C1.0 | rbf_svm_C10.0 | rbf_svm_C100.0 | Transformer |
|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|
| pattern2_seed4444 | - | 0.0% | - | 0.0% | - | - | 0.0% | 0.0% | 0.0% | - | 0.0% | - | 100.0% |
| pattern2_seed456 | - | 0.0% | - | 0.0% | - | - | 0.0% | 0.0% | 0.0% | - | 0.0% | - | 100.0% |
| pattern2_seed789 | - | 0.0% | - | 0.0% | - | - | 0.0% | 0.0% | 0.0% | - | 0.0% | - | 96.8% |
| pattern5_seed1000 | - | 0.0% | - | 0.0% | - | - | 0.0% | 0.0% | 0.0% | - | 0.0% | - | 95.5% |
| pattern5_seed1111 | - | 0.0% | - | 0.0% | - | - | 0.0% | 0.0% | 0.0% | - | 0.0% | - | 95.0% |
| pattern5_seed456 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |

**Key Finding**: All interpolation methods -- KNN, GP, RBF SVM, Random Forest --
achieve **0%** on holdout patterns in input space, regardless of hyperparameters.
The transformer achieves **95-100%**. This is a mathematical consequence of XOR's
linear inseparability: no method operating on input features can bridge this gap.

### Embedding Space (Pre-Transformer, Single Position)

| Model | gp_ls0.1 | gp_ls1.0 | gp_ls10.0 | knn_k1 | knn_k11 | knn_k21 | knn_k3 | knn_k5 | random_forest_100 | rbf_svm_C1.0 | rbf_svm_C10.0 | rbf_svm_C100.0 | Transformer |
|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|
| pattern2_seed4444 | 7.1% | 4.0% | 0.0% | 36.1% | 18.5% | 5.1% | 24.2% | 17.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| pattern2_seed456 | 5.0% | 12.9% | 0.0% | 42.3% | 13.9% | 4.8% | 30.3% | 24.6% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| pattern2_seed789 | 6.0% | 11.8% | 0.0% | 39.8% | 18.2% | 5.1% | 27.2% | 22.6% | 0.0% | 0.0% | 0.0% | 0.0% | 96.8% |
| pattern5_seed1000 | 26.7% | 10.9% | 5.3% | 38.2% | 9.9% | 6.0% | 24.5% | 26.0% | 0.0% | 0.0% | 0.0% | 0.0% | 95.5% |
| pattern5_seed1111 | 12.8% | 23.7% | 1.1% | 38.7% | 10.6% | 1.9% | 26.7% | 24.9% | 0.0% | 0.0% | 0.0% | 0.0% | 95.0% |
| pattern5_seed456 | 12.8% | 8.9% | 0.0% | 34.0% | 16.6% | 2.9% | 28.7% | 21.5% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |

**Key Finding**: Single position's pre-transformer embedding (value projection +
position embedding). Tests whether the embedding layer encodes the output prior to
any transformer computation. A single position cannot contain neighborhood parity by
construction — see Neighborhood Embedding below for the full-neighborhood test.

### Hidden States (Post-Transformer, Single Position)

| Model | gp_ls0.1 | gp_ls1.0 | gp_ls10.0 | knn_k1 | knn_k11 | knn_k21 | knn_k3 | knn_k5 | random_forest_100 | rbf_svm_C1.0 | rbf_svm_C10.0 | rbf_svm_C100.0 | Transformer |
|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|
| pattern2_seed4444 | 97.2% | 98.9% | 100.0% | 96.7% | 96.7% | 96.8% | 96.6% | 96.7% | 98.4% | 97.7% | 94.4% | 0.3% | 100.0% |
| pattern2_seed456 | 91.0% | 83.1% | 99.1% | 92.6% | 93.6% | 95.6% | 93.6% | 95.2% | 99.0% | 94.9% | 86.8% | 0.0% | 100.0% |
| pattern2_seed789 | 0.0% | 0.0% | 99.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 98.6% | 0.0% | 90.0% | 0.0% | 96.8% |
| pattern5_seed1000 | 98.8% | 99.8% | 100.0% | 99.0% | 99.0% | 98.9% | 98.9% | 98.9% | 99.7% | 96.1% | 87.9% | 88.6% | 95.5% |
| pattern5_seed1111 | 82.3% | 93.4% | 97.5% | 81.9% | 83.0% | 68.7% | 82.1% | 82.1% | 94.8% | 1.9% | 1.9% | 8.3% | 95.0% |
| pattern5_seed456 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

**Key Finding**: Post-transformer hidden states are the representations after all
transformer layers have processed the input. If interpolation succeeds here, the
transformer has already computed a representation that makes the answer accessible --
the interesting question is whether this representation is linearly decodable.

### Neighborhood Embedding (Pre-Transformer, Full Neighborhood)

| Model | gp_ls0.1 | gp_ls1.0 | gp_ls10.0 | knn_k1 | knn_k11 | knn_k21 | knn_k3 | knn_k5 | random_forest_100 | rbf_svm_C1.0 | rbf_svm_C10.0 | rbf_svm_C100.0 | Transformer |
|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|
| pattern2_seed4444 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| pattern2_seed456 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| pattern2_seed789 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 96.8% |
| pattern5_seed1000 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 95.5% |
| pattern5_seed1111 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 95.0% |
| pattern5_seed456 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |

**Key Finding**: Concatenated neighborhood embeddings give the probe access to the
same information as the input-space baseline — the full local neighborhood — just
linearly transformed through the embedding layer. If interpolation still fails here,
the embedding transformation adds nothing useful for bridging the XOR gap.

### Neighborhood Hidden States (Post-Transformer, Full Neighborhood)

| Model | gp_ls0.1 | gp_ls1.0 | gp_ls10.0 | knn_k1 | knn_k11 | knn_k21 | knn_k3 | knn_k5 | random_forest_100 | rbf_svm_C1.0 | rbf_svm_C10.0 | rbf_svm_C100.0 | Transformer |
|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|
| pattern2_seed4444 | 1.7% | 94.7% | 98.9% | 95.1% | 94.7% | 95.3% | 95.3% | 95.2% | 98.9% | 98.3% | 88.4% | 51.1% | 100.0% |
| pattern2_seed456 | 1.0% | 70.2% | 99.1% | 73.6% | 73.4% | 76.1% | 73.5% | 73.3% | 99.0% | 58.1% | 25.9% | 52.7% | 100.0% |
| pattern2_seed789 | 0.0% | 89.1% | 96.4% | 89.7% | 90.3% | 90.3% | 90.0% | 89.9% | 96.9% | 10.9% | 0.4% | 4.8% | 96.8% |
| pattern5_seed1000 | 94.8% | 83.5% | 100.0% | 71.4% | 74.4% | 79.1% | 72.9% | 74.6% | 99.8% | 97.8% | 96.4% | 97.4% | 95.5% |
| pattern5_seed1111 | 96.8% | 85.8% | 95.6% | 79.5% | 83.2% | 84.3% | 84.0% | 83.2% | 95.5% | 2.0% | 1.9% | 5.0% | 95.0% |
| pattern5_seed456 | 100.0% | 76.9% | 100.0% | 96.6% | 97.8% | 98.3% | 97.6% | 97.9% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

**Key Finding**: Concatenated post-transformer neighborhood representations. Each
position's hidden state has already been influenced by all other positions via attention,
so the neighborhood concatenation provides redundant but potentially richer information.

## Why This Matters

### The Skeptic's Challenge

A skeptic might claim: "The transformer is just doing sophisticated interpolation."

**Our response:**

1. **Input space interpolation completely fails (0%)** for both KNN and GP
2. The transformer achieves **95-100%** on the exact same task
3. Rule 150 is **pure XOR** - there are no shortcuts or partial patterns to exploit
4. The holdout pattern's nearest neighbors ALL have the WRONG output:
   - Pattern 5 (101) → output 0
   - Nearest neighbors: 001→1, 100→1, 111→1 (all output 1)
   - KNN must predict 1, but correct answer is 0

### The Mechanism

The transformer learns Rule 150 through **constraint propagation**:
- It sees patterns at multiple timesteps (t, t+1, t+2, ...)
- Visible patterns constrain what the holdout pattern MUST be
- The only consistent solution is the true XOR function

This is **inference**, not interpolation.
