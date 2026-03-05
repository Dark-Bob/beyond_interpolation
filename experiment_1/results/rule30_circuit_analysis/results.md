# Rule 30 Circuit Analysis

**Rule 30**: left XOR (center OR right)

**Models Analyzed**: 3

## Cross-Model Summary

| Model | XOR Accuracy | 2-Stage Separation | Neighbor Attn | Input Attr | Decomposition |
|-------|--------------|-------------------|---------------|------------|---------------|
| p0_s4444 | 87.5% | 2.0x | 67.7% | 67.9% | N/A |
| p5_s3333 | 62.5% | 1.7x | 32.3% | 52.3% | N/A |
| p6_s1000 | 100.0% | 2.0x | 49.6% | 49.3% | N/A |

---

# Model 1: Pattern 0

**Path**: `results/rule30_soft/rule30_soft_pattern0_seed4444/model.pt`

## Executive Summary

**XOR Property Accuracy**: 87.5%
(Violations: 1/8)

### Two-Stage XOR Decomposition

**Likely Decomposition**: N/A
**Separation Ratio**: 1.98x

This means layer 1 computes a partial XOR, and layer 2 completes the 3-way XOR.

| Decomposition | Inter-group Dist | Intra-group Dist | Ratio |
|---------------|------------------|------------------|-------|
| center_or_right | 3.91 | 3.79 | 1.03x |
| left_bit | 6.26 | 3.16 | 1.98x |

## 1. Attention Patterns

For XOR, we expect high attention to the 3 neighbor positions (left, center, right).

| Layer | Head | Left | Center | Right | Other | Neighbor Ratio |
|-------|------|------|--------|-------|-------|----------------|
| layer0 | head0 | 74.4% | 0.8% | 13.2% | 11.5% | 88.5% |
| layer0 | head1 | 84.0% | 0.1% | 7.1% | 8.7% | 91.3% |
| layer0 | head2 | 39.9% | 2.1% | 35.5% | 22.5% | 77.5% |
| layer0 | head3 | 5.4% | 1.4% | 3.6% | 89.7% | 10.3% |
| layer1 | head0 | 15.1% | 1.7% | 55.7% | 27.4% | 72.6% |
| layer1 | head1 | 18.7% | 2.8% | 33.4% | 45.1% | 54.9% |
| layer1 | head2 | 29.8% | 1.5% | 33.8% | 34.8% | 65.2% |
| layer1 | head3 | 60.6% | 0.4% | 20.1% | 18.9% | 81.1% |

## 2. Head Ablation

Which attention heads are critical for XOR computation?

**Baseline Accuracy**: 100.0%

| Head | Ablated Acc | Drop | Critical? |
|------|-------------|------|-----------|
| layer0_head0 | 99.6% | 0.4% | no |
| layer0_head1 | 99.3% | 0.7% | no |
| layer0_head2 | 99.8% | 0.2% | no |
| layer0_head3 | 100.0% | 0.0% | no |
| layer1_head0 | 100.0% | 0.0% | no |
| layer1_head1 | 99.4% | 0.6% | no |
| layer1_head2 | 100.0% | 0.0% | no |
| layer1_head3 | 99.9% | 0.1% | no |

## 3. Layer Ablation

Both layers should be critical for 3-way XOR (requires 2 stages).

| Layer | Ablated Acc | Drop | Critical? |
|-------|-------------|------|-----------|
| layer0 | 39.4% | 60.6% | **YES** |
| layer1 | 0.0% | 100.0% | **YES** |

## 4. Activation Patching (Causal Intervention)

Corrupt input, then patch clean activations at each layer to see where computation happens.

**Clean Accuracy**: 100.0%
**Corrupted Accuracy**: 98.9%

| Patch Point | Accuracy | Recovery |
|-------------|----------|----------|
| embedding | 99.0% | 9.1% |
| layer0 | 99.2% | 27.3% |
| layer1 | 100.0% | 100.0% |

## 5. Logit Lens (Early Decoding)

Apply output head at each layer to see when answer becomes decodable.

| Layer | Accuracy | Logit Magnitude |
|-------|----------|----------------|
| embedding | 19.1% | 0.41 |
| layer0 | 0.0% | 1.40 |
| layer1 | 100.0% | 2.82 |

## 6. Input Attribution

Gradient-based attribution: which input positions affect output?

| Position | Attribution |
|----------|-------------|
| Left | 25.8% |
| Center | 18.8% |
| Right | 23.3% |
| Other | 32.1% |

**Neighbor Ratio**: 67.9% (expect ~100% for pure XOR)

## 7. Per-Pattern Accuracy (All 8 Patterns)

| Pattern | Bits (L,C,R) | Expected Output | Accuracy |
|---------|--------------|-----------------|----------|
| pattern_0 | 000 | 0 | 100.0% |
| pattern_1 | 001 | 1 | 100.0% |
| pattern_2 | 010 | 1 | 100.0% |
| pattern_3 | 011 | 1 | 100.0% |
| pattern_4 | 100 | 1 | 100.0% |
| pattern_5 | 101 | 0 | 100.0% |
| pattern_6 | 110 | 0 | 100.0% |
| pattern_7 | 111 | 0 | 100.0% |

## 8. Activation Traces (Step-by-Step)

**Synthetic Test Accuracy**: 7/8

| Pattern | L,C,R | Expected | Predicted | Correct | Final Logit |
|---------|-------|----------|-----------|---------|-------------|
| 0 | 0,0,0 | 0 | 0 | ✓ | -0.30 |
| 1 | 0,0,1 | 1 | 1 | ✓ | 3.65 |
| 2 | 0,1,0 | 1 | 1 | ✓ | 1.21 |
| 3 | 0,1,1 | 1 | 1 | ✓ | 3.81 |
| 4 | 1,0,0 | 1 | 1 | ✓ | 2.54 |
| 5 | 1,0,1 | 0 | 0 | ✓ | -0.95 |
| 6 | 1,1,0 | 0 | 1 | ✗ | 0.48 |
| 7 | 1,1,1 | 0 | 0 | ✓ | -2.86 |

## 9. Linear Probing (Information Availability)

Can we linearly decode L, C, R, and XOR from activations at each layer?

| Layer | Left Acc | Center Acc | Right Acc | XOR Acc |
|-------|----------|------------|-----------|----------|
| embedding | 51.8% | 100.0% | 51.7% | 0.0% |
| layer0 | 98.2% | 100.0% | 70.7% | 0.0% |
| layer1 | 99.4% | 100.0% | 91.6% | 0.0% |

## 10. Superposition Analysis

Are L, C, R represented in separate dimensions or entangled?

| Layer | L-C cos | L-R cos | C-R cos | Orthogonal? | Output Separate? |
|-------|---------|---------|---------|-------------|------------------|
| embedding | 0.00 | 0.00 | 0.00 | ✓ | ✓ |
| layer0 | -0.00 | 0.09 | -0.02 | ✓ | ✗ |
| layer1 | 0.00 | 0.64 | -0.42 | ✗ | ✗ |

## 11. MLP Function Analysis

Does the MLP output correlate with Rule 30 output?

**layer0_mlp**:
- Rule 30 correlation: -0.414
- Parity sum correlation: 0.725

**layer1_mlp**:
- Rule 30 correlation: -0.214
- Parity sum correlation: 0.720

## 12. Weight Decomposition

### Position-Based Attention (QK from position embeddings)

| Layer | Head | Neighbor Score | Total Score | Ratio |
|-------|------|----------------|-------------|-------|
| 0 | 0 | 0.30 | -3.83 | -7.9% |
| 0 | 1 | 10.21 | 12.08 | 84.5% |
| 0 | 2 | -1.67 | -0.68 | 243.8% |
| 0 | 3 | -0.82 | 3.37 | -24.4% |
| 1 | 0 | 10.55 | -18.29 | -57.7% |
| 1 | 1 | 12.93 | 24.18 | 53.5% |
| 1 | 2 | 8.21 | -9.90 | -82.9% |
| 1 | 3 | 10.51 | -4.21 | -249.6% |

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
logit = -0.30 +2.83*L +1.51*C +3.95*R -3.57*L*C -7.43*L*R -1.35*C*R +1.50*L*C*R
```

**Max fit error**: 0.0000

### Logits by Pattern

| Pattern | L,C,R | Sum | XOR | Logit | Prediction |
|---------|-------|-----|-----|-------|------------|
| 0 | 0,0,0 | 0 | 0 | -0.30 | 0 ✓ |
| 1 | 0,0,1 | 1 | 1 | 3.65 | 1 ✓ |
| 2 | 0,1,0 | 1 | 1 | 1.21 | 1 ✓ |
| 3 | 0,1,1 | 2 | 1 | 3.81 | 1 ✓ |
| 4 | 1,0,0 | 1 | 1 | 2.54 | 1 ✓ |
| 5 | 1,0,1 | 2 | 0 | -0.95 | 0 ✓ |
| 6 | 1,1,0 | 2 | 0 | 0.48 | 1 ✗ |
| 7 | 1,1,1 | 3 | 0 | -2.86 | 0 ✓ |

### Layer 1 Parity Neurons

Neurons that distinguish Output=1 from Output=0:

| Neuron | Out=1 mean | Out=0 mean | Difference |
|--------|------------|------------|------------|
| 3 | 2.27 | 0.12 | **2.15** |
| 88 | 1.32 | 0.00 | **1.32** |
| 107 | 0.00 | 1.10 | **-1.10** |
| 86 | 1.00 | 0.02 | **0.99** |
| 27 | 0.00 | 0.98 | **-0.98** |

### Critical Components Summary

**Layer 0 Primary Head**: Head 1 (neighbor attention: 99.0%)

**Layer 1 Parity Neurons**: [3, 88, 107, 86, 27]


---

# Model 2: Pattern 5

**Path**: `results/rule30_soft/rule30_soft_pattern5_seed3333/model.pt`

## Executive Summary

**XOR Property Accuracy**: 62.5%
(Violations: 3/8)

### Two-Stage XOR Decomposition

**Likely Decomposition**: N/A
**Separation Ratio**: 1.74x

This means layer 1 computes a partial XOR, and layer 2 completes the 3-way XOR.

| Decomposition | Inter-group Dist | Intra-group Dist | Ratio |
|---------------|------------------|------------------|-------|
| center_or_right | 4.27 | 5.56 | 0.77x |
| left_bit | 7.83 | 4.50 | 1.74x |

## 1. Attention Patterns

For XOR, we expect high attention to the 3 neighbor positions (left, center, right).

| Layer | Head | Left | Center | Right | Other | Neighbor Ratio |
|-------|------|------|--------|-------|-------|----------------|
| layer0 | head0 | 34.6% | 1.3% | 16.1% | 48.1% | 51.9% |
| layer0 | head1 | 48.5% | 0.9% | 13.3% | 37.3% | 62.7% |
| layer0 | head2 | 30.7% | 1.7% | 15.0% | 52.6% | 47.4% |
| layer0 | head3 | 56.4% | 1.1% | 21.8% | 20.7% | 79.3% |
| layer1 | head0 | 1.1% | 1.0% | 1.9% | 96.0% | 4.0% |
| layer1 | head1 | 0.8% | 1.0% | 1.1% | 97.1% | 2.9% |
| layer1 | head2 | 1.0% | 0.8% | 2.5% | 95.7% | 4.3% |
| layer1 | head3 | 1.6% | 2.4% | 2.2% | 93.7% | 6.3% |

## 2. Head Ablation

Which attention heads are critical for XOR computation?

**Baseline Accuracy**: 100.0%

| Head | Ablated Acc | Drop | Critical? |
|------|-------------|------|-----------|
| layer0_head0 | 99.6% | 0.4% | no |
| layer0_head1 | 99.8% | 0.2% | no |
| layer0_head2 | 99.8% | 0.2% | no |
| layer0_head3 | 99.9% | 0.1% | no |
| layer1_head0 | 99.9% | 0.1% | no |
| layer1_head1 | 99.5% | 0.4% | no |
| layer1_head2 | 100.0% | 0.0% | no |
| layer1_head3 | 100.0% | -0.0% | no |

## 3. Layer Ablation

Both layers should be critical for 3-way XOR (requires 2 stages).

| Layer | Ablated Acc | Drop | Critical? |
|-------|-------------|------|-----------|
| layer0 | 69.9% | 30.1% | **YES** |
| layer1 | 50.3% | 49.7% | **YES** |

## 4. Activation Patching (Causal Intervention)

Corrupt input, then patch clean activations at each layer to see where computation happens.

**Clean Accuracy**: 100.0%
**Corrupted Accuracy**: 0.9%

| Patch Point | Accuracy | Recovery |
|-------------|----------|----------|
| embedding | 98.6% | 98.6% |
| layer0 | 100.0% | 100.0% |
| layer1 | 100.0% | 100.0% |

## 5. Logit Lens (Early Decoding)

Apply output head at each layer to see when answer becomes decodable.

| Layer | Accuracy | Logit Magnitude |
|-------|----------|----------------|
| embedding | 72.0% | 0.75 |
| layer0 | 75.5% | 1.09 |
| layer1 | 100.0% | 2.38 |

## 6. Input Attribution

Gradient-based attribution: which input positions affect output?

| Position | Attribution |
|----------|-------------|
| Left | 16.4% |
| Center | 20.9% |
| Right | 15.0% |
| Other | 47.7% |

**Neighbor Ratio**: 52.3% (expect ~100% for pure XOR)

## 7. Per-Pattern Accuracy (All 8 Patterns)

| Pattern | Bits (L,C,R) | Expected Output | Accuracy |
|---------|--------------|-----------------|----------|
| pattern_0 | 000 | 0 | 100.0% |
| pattern_1 | 001 | 1 | 86.7% |
| pattern_2 | 010 | 1 | 98.4% |
| pattern_3 | 011 | 1 | 99.8% |
| pattern_4 | 100 | 1 | 87.3% |
| pattern_5 | 101 | 0 | 100.0% |
| pattern_6 | 110 | 0 | 99.2% |
| pattern_7 | 111 | 0 | 98.9% |

## 8. Activation Traces (Step-by-Step)

**Synthetic Test Accuracy**: 5/8

| Pattern | L,C,R | Expected | Predicted | Correct | Final Logit |
|---------|-------|----------|-----------|---------|-------------|
| 0 | 0,0,0 | 0 | 0 | ✓ | -2.64 |
| 1 | 0,0,1 | 1 | 1 | ✓ | 2.87 |
| 2 | 0,1,0 | 1 | 0 | ✗ | -1.45 |
| 3 | 0,1,1 | 1 | 1 | ✓ | 3.59 |
| 4 | 1,0,0 | 1 | 1 | ✓ | 3.74 |
| 5 | 1,0,1 | 0 | 1 | ✗ | 2.64 |
| 6 | 1,1,0 | 0 | 1 | ✗ | 1.48 |
| 7 | 1,1,1 | 0 | 0 | ✓ | -3.25 |

## 9. Linear Probing (Information Availability)

Can we linearly decode L, C, R, and XOR from activations at each layer?

| Layer | Left Acc | Center Acc | Right Acc | XOR Acc |
|-------|----------|------------|-----------|----------|
| embedding | 51.6% | 100.0% | 51.7% | 0.0% |
| layer0 | 99.4% | 100.0% | 89.7% | 0.0% |
| layer1 | 99.2% | 99.6% | 88.6% | 0.0% |

## 10. Superposition Analysis

Are L, C, R represented in separate dimensions or entangled?

| Layer | L-C cos | L-R cos | C-R cos | Orthogonal? | Output Separate? |
|-------|---------|---------|---------|-------------|------------------|
| embedding | 0.00 | 0.00 | 0.00 | ✓ | ✓ |
| layer0 | 0.11 | 0.16 | -0.02 | ✓ | ✗ |
| layer1 | -0.26 | 0.46 | -0.65 | ✗ | ✗ |

## 11. MLP Function Analysis

Does the MLP output correlate with Rule 30 output?

**layer0_mlp**:
- Rule 30 correlation: 0.062
- Parity sum correlation: -0.165

**layer1_mlp**:
- Rule 30 correlation: 0.118
- Parity sum correlation: 0.534

## 12. Weight Decomposition

### Position-Based Attention (QK from position embeddings)

| Layer | Head | Neighbor Score | Total Score | Ratio |
|-------|------|----------------|-------------|-------|
| 0 | 0 | 1.49 | 5.70 | 26.1% |
| 0 | 1 | 17.37 | -42.79 | -40.6% |
| 0 | 2 | 23.90 | -18.56 | -128.8% |
| 0 | 3 | 15.31 | -12.37 | -123.8% |
| 1 | 0 | 0.12 | -8.99 | -1.4% |
| 1 | 1 | -1.89 | -31.36 | 6.0% |
| 1 | 2 | 0.55 | 3.22 | 17.0% |
| 1 | 3 | 1.88 | -10.48 | -17.9% |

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
logit = -2.64 +6.38*L +1.20*C +5.51*R -3.45*L*C -6.61*L*R -0.47*C*R -3.16*L*C*R
```

**Max fit error**: 0.0000

### Logits by Pattern

| Pattern | L,C,R | Sum | XOR | Logit | Prediction |
|---------|-------|-----|-----|-------|------------|
| 0 | 0,0,0 | 0 | 0 | -2.64 | 0 ✓ |
| 1 | 0,0,1 | 1 | 1 | 2.87 | 1 ✓ |
| 2 | 0,1,0 | 1 | 1 | -1.45 | 0 ✗ |
| 3 | 0,1,1 | 2 | 1 | 3.59 | 1 ✓ |
| 4 | 1,0,0 | 1 | 1 | 3.74 | 1 ✓ |
| 5 | 1,0,1 | 2 | 0 | 2.64 | 1 ✗ |
| 6 | 1,1,0 | 2 | 0 | 1.48 | 1 ✗ |
| 7 | 1,1,1 | 3 | 0 | -3.25 | 0 ✓ |

### Layer 1 Parity Neurons

Neurons that distinguish Output=1 from Output=0:

| Neuron | Out=1 mean | Out=0 mean | Difference |
|--------|------------|------------|------------|
| 34 | 2.94 | 1.02 | **1.92** |
| 62 | 1.93 | 0.28 | **1.65** |
| 99 | 1.53 | 0.10 | **1.43** |
| 104 | 1.19 | 0.00 | **1.19** |
| 54 | 2.29 | 1.12 | **1.17** |

### Critical Components Summary

**Layer 0 Primary Head**: Head 2 (neighbor attention: 98.5%)

**Layer 1 Parity Neurons**: [34, 62, 99, 104, 54]


---

# Model 3: Pattern 6

**Path**: `results/rule30_soft/rule30_soft_pattern6_seed1000/model.pt`

## Executive Summary

**XOR Property Accuracy**: 100.0%
(Violations: 0/8)

### Two-Stage XOR Decomposition

**Likely Decomposition**: N/A
**Separation Ratio**: 2.00x

This means layer 1 computes a partial XOR, and layer 2 completes the 3-way XOR.

| Decomposition | Inter-group Dist | Intra-group Dist | Ratio |
|---------------|------------------|------------------|-------|
| center_or_right | 4.57 | 2.29 | 2.00x |
| left_bit | 1.89 | 3.37 | 0.56x |

## 1. Attention Patterns

For XOR, we expect high attention to the 3 neighbor positions (left, center, right).

| Layer | Head | Left | Center | Right | Other | Neighbor Ratio |
|-------|------|------|--------|-------|-------|----------------|
| layer0 | head0 | 11.0% | 1.7% | 3.7% | 83.6% | 16.4% |
| layer0 | head1 | 19.6% | 0.7% | 18.5% | 61.2% | 38.8% |
| layer0 | head2 | 53.6% | 3.0% | 22.2% | 21.2% | 78.8% |
| layer0 | head3 | 4.9% | 0.8% | 3.9% | 90.3% | 9.7% |
| layer1 | head0 | 65.6% | 2.0% | 22.6% | 9.7% | 90.3% |
| layer1 | head1 | 60.7% | 1.8% | 19.8% | 17.7% | 82.3% |
| layer1 | head2 | 35.6% | 0.7% | 27.5% | 36.3% | 63.7% |
| layer1 | head3 | 9.4% | 0.8% | 6.9% | 82.9% | 17.1% |

## 2. Head Ablation

Which attention heads are critical for XOR computation?

**Baseline Accuracy**: 100.0%

| Head | Ablated Acc | Drop | Critical? |
|------|-------------|------|-----------|
| layer0_head0 | 100.0% | 0.0% | no |
| layer0_head1 | 100.0% | 0.0% | no |
| layer0_head2 | 100.0% | 0.0% | no |
| layer0_head3 | 100.0% | 0.0% | no |
| layer1_head0 | 100.0% | 0.0% | no |
| layer1_head1 | 100.0% | 0.0% | no |
| layer1_head2 | 97.0% | 3.0% | no |
| layer1_head3 | 100.0% | 0.0% | no |

## 3. Layer Ablation

Both layers should be critical for 3-way XOR (requires 2 stages).

| Layer | Ablated Acc | Drop | Critical? |
|-------|-------------|------|-----------|
| layer0 | 92.4% | 7.6% | no |
| layer1 | 70.2% | 29.8% | **YES** |

## 4. Activation Patching (Causal Intervention)

Corrupt input, then patch clean activations at each layer to see where computation happens.

**Clean Accuracy**: 100.0%
**Corrupted Accuracy**: 1.3%

| Patch Point | Accuracy | Recovery |
|-------------|----------|----------|
| embedding | 97.9% | 97.9% |
| layer0 | 97.9% | 97.9% |
| layer1 | 100.0% | 100.0% |

## 5. Logit Lens (Early Decoding)

Apply output head at each layer to see when answer becomes decodable.

| Layer | Accuracy | Logit Magnitude |
|-------|----------|----------------|
| embedding | 25.8% | 0.81 |
| layer0 | 71.2% | 1.18 |
| layer1 | 100.0% | 6.64 |

## 6. Input Attribution

Gradient-based attribution: which input positions affect output?

| Position | Attribution |
|----------|-------------|
| Left | 27.4% |
| Center | 14.7% |
| Right | 7.2% |
| Other | 50.7% |

**Neighbor Ratio**: 49.3% (expect ~100% for pure XOR)

## 7. Per-Pattern Accuracy (All 8 Patterns)

| Pattern | Bits (L,C,R) | Expected Output | Accuracy |
|---------|--------------|-----------------|----------|
| pattern_0 | 000 | 0 | 100.0% |
| pattern_1 | 001 | 1 | 100.0% |
| pattern_2 | 010 | 1 | 100.0% |
| pattern_3 | 011 | 1 | 100.0% |
| pattern_4 | 100 | 1 | 100.0% |
| pattern_5 | 101 | 0 | 100.0% |
| pattern_6 | 110 | 0 | 100.0% |
| pattern_7 | 111 | 0 | 100.0% |

## 8. Activation Traces (Step-by-Step)

**Synthetic Test Accuracy**: 8/8

| Pattern | L,C,R | Expected | Predicted | Correct | Final Logit |
|---------|-------|----------|-----------|---------|-------------|
| 0 | 0,0,0 | 0 | 0 | ✓ | -6.36 |
| 1 | 0,0,1 | 1 | 1 | ✓ | 6.61 |
| 2 | 0,1,0 | 1 | 1 | ✓ | 7.16 |
| 3 | 0,1,1 | 1 | 1 | ✓ | 7.01 |
| 4 | 1,0,0 | 1 | 1 | ✓ | 6.60 |
| 5 | 1,0,1 | 0 | 0 | ✓ | -6.37 |
| 6 | 1,1,0 | 0 | 0 | ✓ | -4.70 |
| 7 | 1,1,1 | 0 | 0 | ✓ | -6.06 |

## 9. Linear Probing (Information Availability)

Can we linearly decode L, C, R, and XOR from activations at each layer?

| Layer | Left Acc | Center Acc | Right Acc | XOR Acc |
|-------|----------|------------|-----------|----------|
| embedding | 51.7% | 100.0% | 51.6% | 0.0% |
| layer0 | 87.0% | 100.0% | 69.3% | 0.0% |
| layer1 | 91.3% | 100.0% | 73.6% | 0.0% |

## 10. Superposition Analysis

Are L, C, R represented in separate dimensions or entangled?

| Layer | L-C cos | L-R cos | C-R cos | Orthogonal? | Output Separate? |
|-------|---------|---------|---------|-------------|------------------|
| embedding | 0.00 | 0.00 | 0.00 | ✓ | ✓ |
| layer0 | 0.29 | 0.14 | 0.00 | ✓ | ✗ |
| layer1 | -0.26 | 0.18 | 0.15 | ✓ | ✗ |

## 11. MLP Function Analysis

Does the MLP output correlate with Rule 30 output?

**layer0_mlp**:
- Rule 30 correlation: -0.056
- Parity sum correlation: -0.326

**layer1_mlp**:
- Rule 30 correlation: 0.416
- Parity sum correlation: -0.772

## 12. Weight Decomposition

### Position-Based Attention (QK from position embeddings)

| Layer | Head | Neighbor Score | Total Score | Ratio |
|-------|------|----------------|-------------|-------|
| 0 | 0 | 1.16 | 9.80 | 11.8% |
| 0 | 1 | 12.19 | -2.28 | -534.5% |
| 0 | 2 | 9.09 | 7.65 | 118.9% |
| 0 | 3 | -0.43 | 16.33 | -2.6% |
| 1 | 0 | 19.50 | 2.05 | 949.3% |
| 1 | 1 | 22.14 | -17.72 | -125.0% |
| 1 | 2 | 12.81 | 12.60 | 101.7% |
| 1 | 3 | 1.29 | -0.37 | -344.3% |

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
logit = -6.36 +12.96*L +13.52*C +12.97*R -24.82*L*C -25.94*L*R -13.12*C*R +24.73*L*C*R
```

**Max fit error**: 0.0000

### Logits by Pattern

| Pattern | L,C,R | Sum | XOR | Logit | Prediction |
|---------|-------|-----|-----|-------|------------|
| 0 | 0,0,0 | 0 | 0 | -6.36 | 0 ✓ |
| 1 | 0,0,1 | 1 | 1 | 6.61 | 1 ✓ |
| 2 | 0,1,0 | 1 | 1 | 7.16 | 1 ✓ |
| 3 | 0,1,1 | 2 | 1 | 7.01 | 1 ✓ |
| 4 | 1,0,0 | 1 | 1 | 6.60 | 1 ✓ |
| 5 | 1,0,1 | 2 | 0 | -6.37 | 0 ✓ |
| 6 | 1,1,0 | 2 | 0 | -4.70 | 0 ✓ |
| 7 | 1,1,1 | 3 | 0 | -6.06 | 0 ✓ |

### Layer 1 Parity Neurons

Neurons that distinguish Output=1 from Output=0:

| Neuron | Out=1 mean | Out=0 mean | Difference |
|--------|------------|------------|------------|
| 49 | 0.00 | 1.34 | **-1.34** |
| 23 | 0.00 | 1.34 | **-1.34** |
| 17 | 0.00 | 1.28 | **-1.28** |
| 44 | 1.38 | 0.12 | **1.26** |
| 11 | 1.43 | 0.19 | **1.24** |

### Critical Components Summary

**Layer 0 Primary Head**: Head 2 (neighbor attention: 84.2%)

**Layer 1 Parity Neurons**: [49, 23, 17, 44, 11]


---

