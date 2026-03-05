# rule30_knn Results

Generated: 2026-02-02T15:25:43.284767

## Experiment Configuration

### Rule Information
- **Name**: rule30
- **Formula**: `Rule 30: left XOR (center OR right)`
- **Radius**: 1
- **Total patterns**: 8

### Hidden Pattern Sets

| Set | Hidden Count | Outputs | Best Constant | Random | Search Space |
|-----|--------------|---------|---------------|--------|-------------|
| [0] | 1 | 0:0 | 100.0% | 50.0% | 2^1 = 2 |
| [1] | 1 | 1:1 | 100.0% | 50.0% | 2^1 = 2 |
| [2] | 1 | 2:1 | 100.0% | 50.0% | 2^1 = 2 |
| [3] | 1 | 3:1 | 100.0% | 50.0% | 2^1 = 2 |
| [4] | 1 | 4:1 | 100.0% | 50.0% | 2^1 = 2 |
| [5] | 1 | 5:0 | 100.0% | 50.0% | 2^1 = 2 |
| [6] | 1 | 6:0 | 100.0% | 50.0% | 2^1 = 2 |
| [7] | 1 | 7:0 | 100.0% | 50.0% | 2^1 = 2 |

### Truth Table
```
Truth Table for rule30 (radius=1)
=================================
Pattern | L C R | Output | Status
--------|-------|--------|-------
     0  | 0 0 0 |   0    | visible
     1  | 0 0 1 |   1    | visible
     2  | 0 1 0 |   1    | visible
     3  | 0 1 1 |   1    | visible
     4  | 1 0 0 |   1    | visible
     5  | 1 0 1 |   0    | visible
     6  | 1 1 0 |   0    | visible
     7  | 1 1 1 |   0    | visible
--------|-------|--------|-------

Summary:
  Total patterns: 8
  Hidden patterns: 0
  Visible patterns: 8
```

### Training Configuration

- **Unroll mode**: knn_baseline
- **Timesteps**: ?
- **Epochs**: 0
- **Hidden patterns**: 8 sets

## Training Results

### Summary

| Run | Seed | Holdout Acc | Visible Acc | Status |
|-----|------|-------------|-------------|--------|
| rule30_knn_k1_pattern3_seed42 | 42 | 100.0% | 100.0% | OK |
| rule30_knn_k1_pattern0_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k1_pattern2_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k1_pattern4_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k1_pattern1_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k1_pattern5_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k1_pattern7_seed42 | 42 | 100.0% | 100.0% | OK |
| rule30_knn_k1_pattern6_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k3_pattern0_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k3_pattern1_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k3_pattern2_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k3_pattern4_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k3_pattern3_seed42 | 42 | 100.0% | 100.0% | OK |
| rule30_knn_k3_pattern6_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k3_pattern5_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k3_pattern7_seed42 | 42 | 100.0% | 100.0% | OK |
| rule30_knn_k5_pattern2_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k5_pattern0_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k5_pattern1_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k5_pattern3_seed42 | 42 | 100.0% | 100.0% | OK |
| rule30_knn_k5_pattern5_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k5_pattern4_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k5_pattern6_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k7_pattern0_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k5_pattern7_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k7_pattern1_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k7_pattern5_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k7_pattern3_seed42 | 42 | 100.0% | 100.0% | OK |
| rule30_knn_k7_pattern2_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k7_pattern4_seed42 | 42 | 0.0% | 100.0% | OK |
| rule30_knn_k7_pattern7_seed42 | 42 | 100.0% | 100.0% | OK |
| rule30_knn_k7_pattern6_seed42 | 42 | 0.0% | 100.0% | OK |

### Run Configuration

| Run | Hidden Patterns | Mode | Steps | Epochs | Width | Batch | LR | Gumbel Temps |
|-----|----------------|------|-------|--------|-------|-------|----|--------------|
| rule30_knn_k1_pattern3_seed42 | [3] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k1_pattern0_seed42 | [0] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k1_pattern2_seed42 | [2] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k1_pattern4_seed42 | [4] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k1_pattern1_seed42 | [1] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k1_pattern5_seed42 | [5] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k1_pattern7_seed42 | [7] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k1_pattern6_seed42 | [6] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k3_pattern0_seed42 | [0] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k3_pattern1_seed42 | [1] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k3_pattern2_seed42 | [2] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k3_pattern4_seed42 | [4] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k3_pattern3_seed42 | [3] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k3_pattern6_seed42 | [6] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k3_pattern5_seed42 | [5] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k3_pattern7_seed42 | [7] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k5_pattern2_seed42 | [2] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k5_pattern0_seed42 | [0] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k5_pattern1_seed42 | [1] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k5_pattern3_seed42 | [3] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k5_pattern5_seed42 | [5] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k5_pattern4_seed42 | [4] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k5_pattern6_seed42 | [6] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k7_pattern0_seed42 | [0] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k5_pattern7_seed42 | [7] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k7_pattern1_seed42 | [1] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k7_pattern5_seed42 | [5] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k7_pattern3_seed42 | [3] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k7_pattern2_seed42 | [2] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k7_pattern4_seed42 | [4] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k7_pattern7_seed42 | [7] | knn_baseline | - | 0 | - | - | - | - |
| rule30_knn_k7_pattern6_seed42 | [6] | knn_baseline | - | 0 | - | - | - | - |

### Statistics

- **Runs**: 32 successful, 0 failed
- **Mean holdout accuracy**: 21.9%
- **Holdout std dev**: 42.0%
- **Holdout range**: 0.0% - 100.0%
- **Perfect accuracy (100%)**: 7/32 runs

## Training Dynamics

### rule30_knn_k1_pattern3_seed42


### rule30_knn_k1_pattern0_seed42


### rule30_knn_k1_pattern2_seed42


### rule30_knn_k1_pattern4_seed42


### rule30_knn_k1_pattern1_seed42


### rule30_knn_k1_pattern5_seed42


### rule30_knn_k1_pattern7_seed42


### rule30_knn_k1_pattern6_seed42


### rule30_knn_k3_pattern0_seed42


### rule30_knn_k3_pattern1_seed42


### rule30_knn_k3_pattern2_seed42


### rule30_knn_k3_pattern4_seed42


### rule30_knn_k3_pattern3_seed42


### rule30_knn_k3_pattern6_seed42


### rule30_knn_k3_pattern5_seed42


### rule30_knn_k3_pattern7_seed42


### rule30_knn_k5_pattern2_seed42


### rule30_knn_k5_pattern0_seed42


### rule30_knn_k5_pattern1_seed42


### rule30_knn_k5_pattern3_seed42


### rule30_knn_k5_pattern5_seed42


### rule30_knn_k5_pattern4_seed42


### rule30_knn_k5_pattern6_seed42


### rule30_knn_k7_pattern0_seed42


### rule30_knn_k5_pattern7_seed42


### rule30_knn_k7_pattern1_seed42


### rule30_knn_k7_pattern5_seed42


### rule30_knn_k7_pattern3_seed42


### rule30_knn_k7_pattern2_seed42


### rule30_knn_k7_pattern4_seed42


### rule30_knn_k7_pattern7_seed42


### rule30_knn_k7_pattern6_seed42


---
*Full results saved to `results.json`*