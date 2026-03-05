# Rule 150 Circuit Analysis

**Rule 150**: left XOR center XOR right (3-way XOR)

**Models Analyzed**: 2

## Cross-Model Summary

| Model | XOR Accuracy | 2-Stage Separation | Neighbor Attn | Input Attr | Decomposition |
|-------|--------------|-------------------|---------------|------------|---------------|
| p2_s4444 | 100.0% | 0.1x | 54.5% | 46.9% | left XOR (center XOR right) |
| p2_s456 | 100.0% | 0.4x | 51.5% | 37.5% | (left XOR center) XOR right |

---

# Model 1: Pattern 2

**Path**: `results/rule150_soft/rule150_soft_pattern2_seed4444/model.pt`

## Executive Summary

**XOR Property Accuracy**: 100.0%
(Violations: 0/32)

### Two-Stage XOR Decomposition

**Likely Decomposition**: left XOR (center XOR right)
**Separation Ratio**: 0.12x

This means layer 1 computes a partial XOR, and layer 2 completes the 3-way XOR.

| Decomposition | Inter-group Dist | Intra-group Dist | Ratio |
|---------------|------------------|------------------|-------|
| left_xor_center | 0.02 | 3.27 | 0.01x |
| center_xor_right | 0.38 | 3.26 | 0.12x |

## 1. Attention Patterns

For XOR, we expect high attention to the 3 neighbor positions (left, center, right).

| Layer | Head | Left | Center | Right | Other | Neighbor Ratio |
|-------|------|------|--------|-------|-------|----------------|
| layer0 | head0 | 42.3% | 0.3% | 46.9% | 10.6% | 89.4% |
| layer0 | head1 | 5.1% | 1.7% | 5.0% | 88.1% | 11.9% |
| layer0 | head2 | 5.7% | 1.0% | 6.0% | 87.3% | 12.7% |
| layer0 | head3 | 7.2% | 1.1% | 8.8% | 82.9% | 17.1% |
| layer1 | head0 | 49.4% | 0.7% | 44.0% | 5.8% | 94.2% |
| layer1 | head1 | 10.3% | 0.9% | 11.3% | 77.5% | 22.5% |
| layer1 | head2 | 50.4% | 0.1% | 42.0% | 7.6% | 92.4% |
| layer1 | head3 | 51.6% | 0.0% | 44.2% | 4.2% | 95.8% |

## 2. Head Ablation

Which attention heads are critical for XOR computation?

**Baseline Accuracy**: 100.0%

| Head | Ablated Acc | Drop | Critical? |
|------|-------------|------|-----------|
| layer0_head0 | 100.0% | 0.0% | no |
| layer0_head1 | 100.0% | 0.0% | no |
| layer0_head2 | 99.1% | 0.9% | no |
| layer0_head3 | 100.0% | 0.0% | no |
| layer1_head0 | 100.0% | 0.0% | no |
| layer1_head1 | 100.0% | 0.0% | no |
| layer1_head2 | 100.0% | 0.0% | no |
| layer1_head3 | 100.0% | 0.0% | no |

## 3. Layer Ablation

Both layers should be critical for 3-way XOR (requires 2 stages).

| Layer | Ablated Acc | Drop | Critical? |
|-------|-------------|------|-----------|
| layer0 | 20.5% | 79.5% | **YES** |
| layer1 | 0.0% | 100.0% | **YES** |

## 4. Activation Patching (Causal Intervention)

Corrupt input, then patch clean activations at each layer to see where computation happens.

**Clean Accuracy**: 100.0%
**Corrupted Accuracy**: 5.8%

| Patch Point | Accuracy | Recovery |
|-------------|----------|----------|
| embedding | 98.7% | 98.6% |
| layer0 | 98.7% | 98.6% |
| layer1 | 100.0% | 100.0% |

## 5. Logit Lens (Early Decoding)

Apply output head at each layer to see when answer becomes decodable.

| Layer | Accuracy | Logit Magnitude |
|-------|----------|----------------|
| embedding | 1.2% | 1.20 |
| layer0 | 0.0% | 1.54 |
| layer1 | 100.0% | 5.41 |

## 6. Input Attribution

Gradient-based attribution: which input positions affect output?

| Position | Attribution |
|----------|-------------|
| Left | 15.2% |
| Center | 19.1% |
| Right | 12.6% |
| Other | 53.1% |

**Neighbor Ratio**: 46.9% (expect ~100% for pure XOR)

## 7. Per-Pattern Accuracy (All 8 Patterns)

| Pattern | Bits (L,C,R) | Expected Output | Accuracy |
|---------|--------------|-----------------|----------|
| pattern_0 | 000 | 0 | 98.1% |
| pattern_1 | 001 | 1 | 100.0% |
| pattern_2 | 010 | 1 | 100.0% |
| pattern_3 | 011 | 0 | 98.0% |
| pattern_4 | 100 | 1 | 100.0% |
| pattern_5 | 101 | 0 | 96.9% |
| pattern_6 | 110 | 0 | 97.3% |
| pattern_7 | 111 | 1 | 100.0% |

## 8. Activation Traces (Step-by-Step)

**Synthetic Test Accuracy**: 8/8

| Pattern | L,C,R | Expected | Predicted | Correct | Final Logit |
|---------|-------|----------|-----------|---------|-------------|
| 0 | 0,0,0 | 0 | 0 | ✓ | -5.89 |
| 1 | 0,0,1 | 1 | 1 | ✓ | 5.74 |
| 2 | 0,1,0 | 1 | 1 | ✓ | 1.24 |
| 3 | 0,1,1 | 0 | 0 | ✓ | -6.04 |
| 4 | 1,0,0 | 1 | 1 | ✓ | 5.93 |
| 5 | 1,0,1 | 0 | 0 | ✓ | -6.05 |
| 6 | 1,1,0 | 0 | 0 | ✓ | -6.22 |
| 7 | 1,1,1 | 1 | 1 | ✓ | 5.78 |

## 9. Linear Probing (Information Availability)

Can we linearly decode L, C, R, and XOR from activations at each layer?

| Layer | Left Acc | Center Acc | Right Acc | XOR Acc |
|-------|----------|------------|-----------|----------|
| embedding | 51.7% | 100.0% | 51.5% | 51.7% |
| layer0 | 74.0% | 100.0% | 77.6% | 51.8% |
| layer1 | 77.2% | 99.2% | 76.3% | 98.3% |

## 10. Superposition Analysis

Are L, C, R represented in separate dimensions or entangled?

| Layer | L-C cos | L-R cos | C-R cos | Orthogonal? | XOR Separate? |
|-------|---------|---------|---------|-------------|---------------|
| embedding | 0.00 | 0.00 | 0.00 | ✓ | ✓ |
| layer0 | -0.05 | 0.90 | -0.06 | ✗ | ✓ |
| layer1 | -0.30 | 0.22 | -0.35 | ✗ | ✗ |

## 11. MLP Function Analysis

Does the MLP output correlate with XOR?

**layer0_mlp**:
- XOR correlation: -0.005
- Parity sum correlation: -0.782
- Top parity-detecting neurons: [25, 51, 15, 100, 3]
- Their XOR=1 vs XOR=0 difference: ['0.00', '-0.00', '0.00', '-0.01', '-0.01']

**layer1_mlp**:
- XOR correlation: -0.266
- Parity sum correlation: 0.193
- Top parity-detecting neurons: [76, 91, 1, 54, 102]
- Their XOR=1 vs XOR=0 difference: ['-0.51', '0.53', '0.55', '0.62', '0.65']

## 12. Weight Decomposition

### Position-Based Attention (QK from position embeddings)

| Layer | Head | Neighbor Score | Total Score | Ratio |
|-------|------|----------------|-------------|-------|
| 0 | 0 | 17.93 | -23.16 | -77.4% |
| 0 | 1 | 1.05 | -2.27 | -46.2% |
| 0 | 2 | 0.75 | 10.85 | 6.9% |
| 0 | 3 | 1.67 | 6.25 | 26.7% |
| 1 | 0 | 22.06 | -26.90 | -82.0% |
| 1 | 1 | 0.87 | -7.64 | -11.4% |
| 1 | 2 | 3.16 | 9.36 | 33.8% |
| 1 | 3 | 19.56 | 57.49 | 34.0% |

## 13. Explicit Circuit Extraction

### The Complete XOR Circuit

```
Input: L (left), C (center), R (right) ∈ {0, 1}
Output: XOR(L, C, R) = L ⊕ C ⊕ R

Stage: embedding
  Input bit × value_weight + position_embedding
Stage: layer0_attention
  Attention gathers L, C, R to position C
Stage: layer0_mlp
  MLP processes gathered information
Stage: layer1_mlp
  MLP computes parity via threshold neurons
Stage: output_projection
  Linear projection to logit
```

### Fitted Polynomial Formula

The logit can be expressed as:

```
logit = -5.89 +11.82*L +7.13*C +11.63*R -19.28*L*C -23.60*L*R -18.91*C*R +42.88*L*C*R
```

**Max fit error**: 0.0000

### Logits by Pattern

| Pattern | L,C,R | Sum | XOR | Logit | Prediction |
|---------|-------|-----|-----|-------|------------|
| 0 | 0,0,0 | 0 | 0 | -5.89 | 0 ✓ |
| 1 | 0,0,1 | 1 | 1 | 5.74 | 1 ✓ |
| 2 | 0,1,0 | 1 | 1 | 1.24 | 1 ✓ |
| 3 | 0,1,1 | 2 | 0 | -6.04 | 0 ✓ |
| 4 | 1,0,0 | 1 | 1 | 5.93 | 1 ✓ |
| 5 | 1,0,1 | 2 | 0 | -6.05 | 0 ✓ |
| 6 | 1,1,0 | 2 | 0 | -6.22 | 0 ✓ |
| 7 | 1,1,1 | 3 | 1 | 5.78 | 1 ✓ |

### Layer 1 Parity Neurons

Neurons that distinguish XOR=1 from XOR=0:

| Neuron | XOR=1 mean | XOR=0 mean | Difference |
|--------|------------|------------|------------|
| 102 | 0.65 | 0.00 | **0.65** |
| 54 | 0.62 | 0.00 | **0.62** |
| 1 | 0.55 | 0.00 | **0.55** |
| 91 | 0.53 | 0.00 | **0.53** |
| 76 | 0.00 | 0.51 | **-0.51** |

### Critical Components Summary

**Layer 0 Primary Head**: Head 0 (neighbor attention: 95.6%)

**Layer 1 Parity Neurons**: [102, 54, 1, 91, 76]


---

# Model 2: Pattern 2

**Path**: `results/rule150_soft/rule150_soft_pattern2_seed456/model.pt`

## Executive Summary

**XOR Property Accuracy**: 100.0%
(Violations: 0/32)

### Two-Stage XOR Decomposition

**Likely Decomposition**: (left XOR center) XOR right
**Separation Ratio**: 0.42x

This means layer 1 computes a partial XOR, and layer 2 completes the 3-way XOR.

| Decomposition | Inter-group Dist | Intra-group Dist | Ratio |
|---------------|------------------|------------------|-------|
| left_xor_center | 1.69 | 4.01 | 0.42x |
| center_xor_right | 1.18 | 4.06 | 0.29x |

## 1. Attention Patterns

For XOR, we expect high attention to the 3 neighbor positions (left, center, right).

| Layer | Head | Left | Center | Right | Other | Neighbor Ratio |
|-------|------|------|--------|-------|-------|----------------|
| layer0 | head0 | 24.3% | 0.9% | 24.3% | 50.5% | 49.5% |
| layer0 | head1 | 32.7% | 0.3% | 30.7% | 36.4% | 63.6% |
| layer0 | head2 | 12.9% | 0.6% | 12.3% | 74.2% | 25.8% |
| layer0 | head3 | 37.3% | 0.5% | 39.0% | 23.2% | 76.8% |
| layer1 | head0 | 1.2% | 1.6% | 1.3% | 95.8% | 4.2% |
| layer1 | head1 | 44.5% | 0.1% | 50.3% | 5.1% | 94.9% |
| layer1 | head2 | 46.0% | 0.2% | 43.9% | 9.9% | 90.1% |
| layer1 | head3 | 2.3% | 1.4% | 3.2% | 93.1% | 6.9% |

## 2. Head Ablation

Which attention heads are critical for XOR computation?

**Baseline Accuracy**: 100.0%

| Head | Ablated Acc | Drop | Critical? |
|------|-------------|------|-----------|
| layer0_head0 | 87.4% | 12.6% | **YES** |
| layer0_head1 | 100.0% | 0.0% | no |
| layer0_head2 | 100.0% | 0.0% | no |
| layer0_head3 | 100.0% | 0.0% | no |
| layer1_head0 | 100.0% | 0.0% | no |
| layer1_head1 | 100.0% | 0.0% | no |
| layer1_head2 | 100.0% | 0.0% | no |
| layer1_head3 | 100.0% | 0.0% | no |

## 3. Layer Ablation

Both layers should be critical for 3-way XOR (requires 2 stages).

| Layer | Ablated Acc | Drop | Critical? |
|-------|-------------|------|-----------|
| layer0 | 13.1% | 86.9% | **YES** |
| layer1 | 0.0% | 100.0% | **YES** |

## 4. Activation Patching (Causal Intervention)

Corrupt input, then patch clean activations at each layer to see where computation happens.

**Clean Accuracy**: 100.0%
**Corrupted Accuracy**: 5.6%

| Patch Point | Accuracy | Recovery |
|-------------|----------|----------|
| embedding | 98.7% | 98.6% |
| layer0 | 100.0% | 100.0% |
| layer1 | 100.0% | 100.0% |

## 5. Logit Lens (Early Decoding)

Apply output head at each layer to see when answer becomes decodable.

| Layer | Accuracy | Logit Magnitude |
|-------|----------|----------------|
| embedding | 2.7% | 1.15 |
| layer0 | 0.0% | 1.56 |
| layer1 | 100.0% | 5.50 |

## 6. Input Attribution

Gradient-based attribution: which input positions affect output?

| Position | Attribution |
|----------|-------------|
| Left | 11.6% |
| Center | 14.3% |
| Right | 11.5% |
| Other | 62.5% |

**Neighbor Ratio**: 37.5% (expect ~100% for pure XOR)

## 7. Per-Pattern Accuracy (All 8 Patterns)

| Pattern | Bits (L,C,R) | Expected Output | Accuracy |
|---------|--------------|-----------------|----------|
| pattern_0 | 000 | 0 | 98.9% |
| pattern_1 | 001 | 1 | 100.0% |
| pattern_2 | 010 | 1 | 100.0% |
| pattern_3 | 011 | 0 | 97.2% |
| pattern_4 | 100 | 1 | 100.0% |
| pattern_5 | 101 | 0 | 96.5% |
| pattern_6 | 110 | 0 | 97.0% |
| pattern_7 | 111 | 1 | 100.0% |

## 8. Activation Traces (Step-by-Step)

**Synthetic Test Accuracy**: 8/8

| Pattern | L,C,R | Expected | Predicted | Correct | Final Logit |
|---------|-------|----------|-----------|---------|-------------|
| 0 | 0,0,0 | 0 | 0 | ✓ | -6.50 |
| 1 | 0,0,1 | 1 | 1 | ✓ | 6.41 |
| 2 | 0,1,0 | 1 | 1 | ✓ | 1.76 |
| 3 | 0,1,1 | 0 | 0 | ✓ | -6.44 |
| 4 | 1,0,0 | 1 | 1 | ✓ | 6.08 |
| 5 | 1,0,1 | 0 | 0 | ✓ | -6.27 |
| 6 | 1,1,0 | 0 | 0 | ✓ | -6.04 |
| 7 | 1,1,1 | 1 | 1 | ✓ | 6.63 |

## 9. Linear Probing (Information Availability)

Can we linearly decode L, C, R, and XOR from activations at each layer?

| Layer | Left Acc | Center Acc | Right Acc | XOR Acc |
|-------|----------|------------|-----------|----------|
| embedding | 51.5% | 100.0% | 51.5% | 51.5% |
| layer0 | 76.8% | 100.0% | 73.0% | 61.7% |
| layer1 | 76.4% | 99.2% | 75.3% | 98.4% |

## 10. Superposition Analysis

Are L, C, R represented in separate dimensions or entangled?

| Layer | L-C cos | L-R cos | C-R cos | Orthogonal? | XOR Separate? |
|-------|---------|---------|---------|-------------|---------------|
| embedding | 0.00 | 0.00 | 0.00 | ✓ | ✓ |
| layer0 | -0.29 | 0.87 | -0.27 | ✗ | ✓ |
| layer1 | -0.57 | 0.76 | -0.71 | ✗ | ✗ |

## 11. MLP Function Analysis

Does the MLP output correlate with XOR?

**layer0_mlp**:
- XOR correlation: -0.473
- Parity sum correlation: 0.078
- Top parity-detecting neurons: [92, 29, 108, 24, 64]
- Their XOR=1 vs XOR=0 difference: ['-0.21', '-0.25', '-0.26', '-0.26', '0.26']

**layer1_mlp**:
- XOR correlation: -0.270
- Parity sum correlation: -0.740
- Top parity-detecting neurons: [45, 23, 35, 78, 20]
- Their XOR=1 vs XOR=0 difference: ['0.91', '0.94', '-0.94', '0.99', '1.00']

## 12. Weight Decomposition

### Position-Based Attention (QK from position embeddings)

| Layer | Head | Neighbor Score | Total Score | Ratio |
|-------|------|----------------|-------------|-------|
| 0 | 0 | 12.08 | -5.18 | -233.4% |
| 0 | 1 | 2.73 | 2.63 | 103.5% |
| 0 | 2 | 10.31 | -16.12 | -64.0% |
| 0 | 3 | 18.63 | 11.33 | 164.5% |
| 1 | 0 | 0.38 | 5.02 | 7.5% |
| 1 | 1 | 17.33 | 6.21 | 279.2% |
| 1 | 2 | 5.19 | -28.06 | -18.5% |
| 1 | 3 | -1.93 | 1.55 | -124.7% |

## 13. Explicit Circuit Extraction

### The Complete XOR Circuit

```
Input: L (left), C (center), R (right) ∈ {0, 1}
Output: XOR(L, C, R) = L ⊕ C ⊕ R

Stage: embedding
  Input bit × value_weight + position_embedding
Stage: layer0_attention
  Attention gathers L, C, R to position C
Stage: layer0_mlp
  MLP processes gathered information
Stage: layer1_mlp
  MLP computes parity via threshold neurons
Stage: output_projection
  Linear projection to logit
```

### Fitted Polynomial Formula

The logit can be expressed as:

```
logit = -6.50 +12.59*L +8.26*C +12.91*R -20.39*L*C -25.27*L*R -21.11*C*R +46.14*L*C*R
```

**Max fit error**: 0.0000

### Logits by Pattern

| Pattern | L,C,R | Sum | XOR | Logit | Prediction |
|---------|-------|-----|-----|-------|------------|
| 0 | 0,0,0 | 0 | 0 | -6.50 | 0 ✓ |
| 1 | 0,0,1 | 1 | 1 | 6.41 | 1 ✓ |
| 2 | 0,1,0 | 1 | 1 | 1.76 | 1 ✓ |
| 3 | 0,1,1 | 2 | 0 | -6.44 | 0 ✓ |
| 4 | 1,0,0 | 1 | 1 | 6.08 | 1 ✓ |
| 5 | 1,0,1 | 2 | 0 | -6.27 | 0 ✓ |
| 6 | 1,1,0 | 2 | 0 | -6.04 | 0 ✓ |
| 7 | 1,1,1 | 3 | 1 | 6.63 | 1 ✓ |

### Layer 1 Parity Neurons

Neurons that distinguish XOR=1 from XOR=0:

| Neuron | XOR=1 mean | XOR=0 mean | Difference |
|--------|------------|------------|------------|
| 20 | 1.00 | 0.00 | **1.00** |
| 78 | 0.99 | 0.00 | **0.99** |
| 35 | 0.02 | 0.96 | **-0.94** |
| 23 | 0.94 | 0.00 | **0.94** |
| 45 | 0.91 | 0.00 | **0.91** |

### Critical Components Summary

**Layer 0 Primary Head**: Head 3 (neighbor attention: 98.4%)

**Layer 1 Parity Neurons**: [20, 78, 35, 23, 45]


---

