# Interpolation Baseline Results: Radius-2 Rule D

## Overview

Rule D: `left1 XOR ((center OR right1) AND (left2 OR right2))`
Top-level XOR makes it linearly inseparable.
5-bit neighborhoods (radius=2), 32 total patterns, 8 hidden (k=8).

Tests interpolation on models from `radius2_rule_d_k8_soft` that achieved 95%+ holdout.

## Input Space (The Critical Test)

| Model | gp | gp_ls0.1 | gp_ls1.0 | gp_ls10.0 | knn_k1 | knn_k11 | knn_k21 | knn_k3 | knn_k5 | random_forest_100 | rbf_svm_C1.0 | rbf_svm_C10.0 | rbf_svm_C100.0 | Transformer |
|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|
| seed1000 | 49.8% | - | 49.8% | - | 12.5% | - | - | 0.0% | 24.9% | 62.5% | - | 49.8% | - | 96.4% |
| seed1111 | 50.1% | - | 49.8% | - | 0.0% | - | - | 0.0% | 12.3% | 62.4% | - | 49.8% | - | 98.2% |
| seed123 | 49.8% | - | 50.3% | - | 12.7% | - | - | 0.0% | 0.0% | 62.6% | - | 50.2% | - | 96.9% |
| seed2222 | 49.8% | - | 49.8% | - | 0.0% | - | - | 62.3% | 0.0% | 62.3% | - | 49.8% | - | 99.9% |
| seed4444 | 50.3% | - | 49.8% | - | 0.0% | - | - | 12.6% | 0.0% | 62.3% | - | 49.8% | - | 97.5% |
| seed456 | 50.1% | - | 49.8% | - | 0.0% | - | - | 0.0% | 0.0% | 62.3% | - | 49.8% | - | 96.5% |
| seed5555 | 49.8% | - | 49.9% | - | 25.1% | - | - | 12.6% | 0.0% | 62.7% | - | 50.1% | - | 100.0% |
| seed789 | 50.1% | - | 49.9% | - | 0.0% | - | - | 0.0% | 0.0% | 62.6% | - | 49.8% | - | 99.0% |

Rule D has XOR at its top level but is not pure parity — the internal OR/AND structure
makes it partially decomposable. Unlike pure XOR (Rule 150) where every neighbor has
opposite output guaranteeing 0%, Rule D allows some methods partial success:
Random Forest reaches ~62.5%, KNN varies by k and seed (0-62%). All remain far
below the transformer's 98%.

## Embedding Space (Pre-Transformer)

| Model | gp | gp_ls0.1 | gp_ls1.0 | gp_ls10.0 | knn_k1 | knn_k11 | knn_k21 | knn_k3 | knn_k5 | random_forest_100 | rbf_svm_C1.0 | rbf_svm_C10.0 | rbf_svm_C100.0 | Transformer |
|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|
| seed1000 | - | 44.4% | 44.1% | 39.4% | 48.1% | 46.2% | 42.9% | 49.0% | 45.4% | 37.1% | 37.2% | 37.2% | 37.2% | 96.4% |
| seed1111 | - | 45.0% | 42.6% | 39.7% | 46.0% | 43.7% | 42.2% | 47.4% | 45.2% | 37.0% | 37.1% | 37.1% | 37.1% | 98.2% |
| seed123 | - | 44.4% | 44.2% | 38.8% | 50.1% | 41.7% | 42.8% | 47.5% | 47.7% | 37.0% | 37.1% | 37.1% | 37.1% | 96.9% |
| seed2222 | - | 44.4% | 43.9% | 39.4% | 48.9% | 45.1% | 42.9% | 47.8% | 47.5% | 37.0% | 37.0% | 37.1% | 37.1% | 99.9% |
| seed4444 | - | 44.4% | 43.9% | 39.2% | 47.7% | 44.3% | 43.9% | 46.0% | 46.3% | 37.0% | 37.0% | 37.2% | 37.2% | 97.5% |
| seed456 | - | 45.0% | 43.9% | 39.0% | 48.5% | 41.8% | 41.4% | 46.7% | 47.4% | 37.0% | 37.6% | 37.1% | 37.1% | 96.5% |
| seed5555 | - | 44.6% | 42.4% | 43.1% | 48.5% | 43.5% | 43.7% | 46.8% | 47.9% | 37.0% | 37.2% | 37.2% | 37.2% | 100.0% |
| seed789 | - | 44.4% | 42.6% | 39.6% | 48.3% | 45.2% | 43.0% | 48.3% | 46.9% | 37.3% | 37.2% | 37.1% | 37.1% | 99.0% |

## Hidden States (Post-Transformer)

| Model | gp | gp_ls0.1 | gp_ls1.0 | gp_ls10.0 | knn_k1 | knn_k11 | knn_k21 | knn_k3 | knn_k5 | random_forest_100 | rbf_svm_C1.0 | rbf_svm_C10.0 | rbf_svm_C100.0 | Transformer |
|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|-------|
| seed1000 | - | 90.1% | 98.6% | 95.0% | 98.6% | 98.7% | 98.8% | 98.6% | 98.7% | 98.3% | 95.8% | 97.1% | 97.8% | 96.4% |
| seed1111 | - | 80.2% | 95.9% | 97.0% | 97.1% | 97.4% | 97.5% | 97.6% | 97.5% | 98.0% | 96.5% | 98.0% | 97.8% | 98.2% |
| seed123 | - | 82.8% | 98.3% | 95.3% | 97.7% | 97.7% | 98.0% | 97.8% | 97.7% | 98.0% | 97.5% | 98.7% | 98.3% | 96.9% |
| seed2222 | - | 90.5% | 95.3% | 94.7% | 99.1% | 97.0% | 97.4% | 98.4% | 98.2% | 98.1% | 99.8% | 99.8% | 99.8% | 99.9% |
| seed4444 | - | 81.2% | 97.4% | 97.2% | 95.6% | 95.9% | 91.9% | 90.3% | 94.4% | 97.6% | 96.2% | 97.7% | 95.8% | 97.5% |
| seed456 | - | 84.7% | 98.7% | 95.7% | 98.8% | 98.6% | 98.5% | 98.7% | 98.7% | 99.0% | 99.0% | 99.2% | 99.5% | 96.5% |
| seed5555 | - | 86.8% | 97.9% | 98.4% | 100.0% | 99.9% | 99.1% | 100.0% | 99.9% | 99.9% | 100.0% | 100.0% | 100.0% | 100.0% |
| seed789 | - | 83.1% | 97.9% | 97.8% | 98.6% | 98.6% | 98.5% | 98.4% | 98.6% | 98.2% | 97.4% | 98.3% | 98.2% | 99.0% |

## Summary

- **Best input-space interpolation on holdout**: 62.5% (Random Forest)
- **Transformer mean holdout**: 98.0%
- **Models tested**: 8 (all with 95%+ transformer holdout)
- **Methods tested**: 13 (gp, gp_ls0.1, gp_ls1.0, gp_ls10.0, knn_k1, knn_k11, knn_k21, knn_k3, knn_k5, random_forest_100, rbf_svm_C1.0, rbf_svm_C10.0, rbf_svm_C100.0)

Rule D has XOR at its top level but is less complex than pure parity — its internal
OR/AND structure allows partial interpolation success (RF ~62.5%). The transformer's
98% still far exceeds the best input-space baseline. For pure XOR (Rule 150), all
methods achieve exactly 0% — the maximally hard case for interpolation.