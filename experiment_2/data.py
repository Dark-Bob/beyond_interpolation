"""
Data generation for the balanced symbolic operator benchmark.

Key features:
- Exact marginal balancing: each operator appears equally in each slot
- Unambiguous test filtering: exactly one chain explains each example
- Fresh u computation: output includes f = e op2 u (not copyable from input)
- Symbol remapping support
"""

import random
import math
from collections import defaultdict, Counter

import numpy as np
import torch
from torch.utils.data import Dataset

from config import (
    N, MASK, OPERATORS, OP_LIST, NUM_OPS, ALL_CHAINS,
    OPAQUE_MAP,
)


# ---- Vocabulary ----

SPECIAL_TOKENS = ['<pad>', '<sos>', '<eos>', ';']
NUMBER_TOKENS = [str(i) for i in range(N)]
FAMILIAR_OP_TOKENS = ['^', '|', '&', 'r', 'd', 'L', 'R', '=']
OPAQUE_OP_TOKENS = ['P', 'Q', 'S', 'T', 'U', 'V', 'W', '=']


def build_vocab(use_opaque=False):
    """Build vocabulary with familiar or opaque operator symbols."""
    op_tokens = OPAQUE_OP_TOKENS if use_opaque else FAMILIAR_OP_TOKENS
    vocab = SPECIAL_TOKENS + NUMBER_TOKENS + op_tokens
    # Deduplicate while preserving order
    seen = set()
    deduped = []
    for t in vocab:
        if t not in seen:
            seen.add(t)
            deduped.append(t)
    token_to_id = {t: i for i, t in enumerate(deduped)}
    id_to_token = {i: t for i, t in enumerate(deduped)}
    return deduped, token_to_id, id_to_token


# Default familiar vocab
VOCAB, TOKEN_TO_ID, ID_TO_TOKEN = build_vocab(use_opaque=False)
PAD_ID = TOKEN_TO_ID['<pad>']
SOS_ID = TOKEN_TO_ID['<sos>']
EOS_ID = TOKEN_TO_ID['<eos>']
SEP_ID = TOKEN_TO_ID[';']


def get_op_token_id(op_symbol, token_to_id, use_opaque=False):
    """Get token ID for an operator, applying remapping if opaque."""
    if use_opaque:
        return token_to_id[OPAQUE_MAP[op_symbol]]
    return token_to_id[op_symbol]


# ---- Unambiguous example generation ----

def find_valid_chains(a, b, c, d):
    """Find all operator pairs (op1, op2) such that (a op1 b) op2 c == d."""
    valid = []
    for op1 in OP_LIST:
        e = OPERATORS[op1](a, b)
        for op2 in OP_LIST:
            if OPERATORS[op2](e, c) == d:
                valid.append((op1, op2))
    return valid


# ---- Precomputed unambiguous lookup (numpy-vectorized) ----

def _build_op_tables():
    """Precompute op1(a,b) and op2(e,c) for all values using numpy.

    Returns dict mapping op_symbol -> 2D numpy array of shape (N, N).
    """
    a_vals = np.arange(N, dtype=np.int32)
    tables = {}
    for sym, fn in OPERATORS.items():
        tab = np.zeros((N, N), dtype=np.int32)
        for x in range(N):
            for y in range(N):
                tab[x, y] = fn(x, y)
        tables[sym] = tab
    return tables

_OP_TABLES = _build_op_tables()

# Cache for unambiguous indices per chain
_UNAMBIGUOUS_CACHE = {}

def _precompute_unambiguous(chain):
    """Precompute all unambiguous (a,b,c) triples for a chain using numpy.

    Returns array of shape (K, 5): columns are (a, b, c, e, d) for K unambiguous triples.
    """
    if chain in _UNAMBIGUOUS_CACHE:
        return _UNAMBIGUOUS_CACHE[chain]

    op1_sym, op2_sym = chain[0], chain[1]

    # Compute d = op2(op1(a,b), c) for the target chain
    e_table = _OP_TABLES[op1_sym]  # (N, N): e_table[a,b] = op1(a,b)

    # For all (a,b): get e values -> shape (N, N)
    # For all (a,b,c): d = op2(e, c)
    # We need shape (N, N, N) for d[a,b,c]

    # e[a,b] from target chain
    e_abc = e_table  # shape (N, N)
    d2_table = _OP_TABLES[op2_sym]  # (N, N): d2_table[e,c] = op2(e,c)

    # d[a,b,c] = d2_table[e[a,b], c]
    # Use advanced indexing: for each (a,b), look up d2_table[e[a,b], :]
    target_d = d2_table[e_abc.ravel(), :].reshape(N, N, N)  # (N, N, N): target_d[a,b,c]

    # Now count how many chains produce the same d for each (a,b,c)
    # For each of 49 chains (op1', op2'), compute d'[a,b,c] = op2'(op1'(a,b), c)
    # Count matches where d'[a,b,c] == target_d[a,b,c]

    match_count = np.zeros((N, N, N), dtype=np.int32)

    for c1 in OP_LIST:
        e1 = _OP_TABLES[c1]  # (N, N)
        for c2 in OP_LIST:
            d2 = _OP_TABLES[c2]  # (N, N)
            # d_prime[a,b,c] = d2[e1[a,b], c]
            d_prime = d2[e1.ravel(), :].reshape(N, N, N)
            match_count += (d_prime == target_d).astype(np.int32)

    # Unambiguous = exactly 1 match (the target chain itself)
    unamb_mask = (match_count == 1)

    # Get indices
    aa, bb, cc = np.where(unamb_mask)
    ee = e_abc[aa, bb]
    dd = target_d[aa, bb, cc]

    result = np.stack([aa, bb, cc, ee, dd], axis=1).astype(np.int32)
    _UNAMBIGUOUS_CACHE[chain] = result
    return result


def generate_unambiguous_pool(chain, num_samples, seed=None):
    """Generate unambiguous examples for a specific chain.

    Uses precomputed numpy lookup for speed.
    """
    rng = random.Random(seed) if seed is not None else random.Random()
    np_rng = np.random.RandomState(seed if seed is not None else None)

    op1_sym, op2_sym = chain[0], chain[1]
    op2_fn = OPERATORS[op2_sym]

    # Get precomputed unambiguous triples
    unamb = _precompute_unambiguous(chain)

    if len(unamb) == 0:
        return []

    # Sample from them
    if num_samples <= len(unamb):
        indices = np_rng.choice(len(unamb), size=num_samples, replace=False)
    else:
        indices = np_rng.choice(len(unamb), size=num_samples, replace=True)

    selected = unamb[indices]

    examples = []
    for row in selected:
        a, b, c, e, d = int(row[0]), int(row[1]), int(row[2]), int(row[3]), int(row[4])
        u = rng.randint(0, N - 1)
        f = op2_fn(e, u)
        examples.append({
            'a': a, 'b': b, 'c': c, 'd': d, 'u': u,
            'e': e, 'f': f,
            'chain': chain, 'op1': op1_sym, 'op2': op2_sym,
        })

    return examples


# ---- Balanced sampling ----

def compute_balanced_weights(holdout_chain):
    """Compute the balanced weighting scheme for training chains.

    For m operators, with held-out pair (alpha, beta):
      w(alpha, beta) = 0
      w(alpha, j != beta) = m - 1
      w(i != alpha, beta) = m - 1
      w(i != alpha, j != beta) = m - 2

    This gives equal row sums and equal column sums, eliminating
    unigram and slot-conditioned marginal shortcuts.
    """
    m = NUM_OPS
    alpha, beta = holdout_chain[0], holdout_chain[1]

    weights = {}
    for op1 in OP_LIST:
        for op2 in OP_LIST:
            chain = op1 + op2
            if op1 == alpha and op2 == beta:
                weights[chain] = 0
            elif op1 == alpha or op2 == beta:
                weights[chain] = m - 1  # 6
            else:
                weights[chain] = m - 2  # 5

    return weights


def verify_balanced_marginals(weights):
    """Verify that the weighting scheme produces equal marginals."""
    row_sums = defaultdict(float)
    col_sums = defaultdict(float)
    for chain, w in weights.items():
        op1, op2 = chain[0], chain[1]
        row_sums[op1] += w
        col_sums[op2] += w

    row_vals = list(row_sums.values())
    col_vals = list(col_sums.values())

    row_balanced = all(abs(v - row_vals[0]) < 1e-10 for v in row_vals)
    col_balanced = all(abs(v - col_vals[0]) < 1e-10 for v in col_vals)

    return row_balanced and col_balanced, dict(row_sums), dict(col_sums)


def generate_balanced_dataset(num_total_examples, holdout_chain, seed=None):
    """Generate a balanced training dataset.

    Distributes examples across chains according to the balanced weighting
    scheme, then generates unambiguous examples for each chain.
    """
    weights = compute_balanced_weights(holdout_chain)

    # Verify balance
    balanced, row_sums, col_sums = verify_balanced_marginals(weights)
    if not balanced:
        raise ValueError(f"Weighting scheme is not balanced! rows={row_sums}, cols={col_sums}")

    # Compute per-chain sample counts proportional to weights
    total_weight = sum(weights.values())
    chain_counts = {}
    allocated = 0
    chains_by_weight = sorted(weights.items(), key=lambda x: x[1], reverse=True)

    for chain, w in chains_by_weight:
        if w == 0:
            chain_counts[chain] = 0
        else:
            count = round(num_total_examples * w / total_weight)
            chain_counts[chain] = count
            allocated += count

    # Adjust rounding errors
    diff = num_total_examples - allocated
    nonzero_chains = [c for c, w in weights.items() if w > 0]
    for i in range(abs(diff)):
        idx = i % len(nonzero_chains)
        chain_counts[nonzero_chains[idx]] += 1 if diff > 0 else -1

    # Generate examples
    all_examples = []
    for idx, (chain, count) in enumerate(chain_counts.items()):
        if count == 0:
            continue
        chain_seed = seed + idx * 10000 if seed is not None else None
        examples = generate_unambiguous_pool(chain, count, seed=chain_seed)
        if len(examples) < count:
            print(f"  Warning: chain {chain} only produced {len(examples)}/{count} unambiguous examples")
        all_examples.extend(examples)

    if seed is not None:
        random.Random(seed + 999999).shuffle(all_examples)

    return all_examples, chain_counts


def generate_test_dataset(num_per_chain, chains, seed=None):
    """Generate test data with equal examples per chain."""
    all_examples = []
    for idx, chain in enumerate(chains):
        chain_seed = seed + idx * 10000 if seed is not None else None
        examples = generate_unambiguous_pool(chain, num_per_chain, seed=chain_seed)
        all_examples.extend(examples)
    return all_examples


# ---- Tokenization ----

def build_tokens(example, token_to_id, use_opaque=False):
    """Build input and output token sequences for an example.

    Input:  a b c d u  (5 numbers)
    Output: <sos> a op1 b = e ; e op2 u = f ; op1 op2 <eos>
    """
    a, b, c, d, u = example['a'], example['b'], example['c'], example['d'], example['u']
    e, f = example['e'], example['f']
    op1, op2 = example['op1'], example['op2']

    def num(n):
        return token_to_id[str(n)]

    eq = token_to_id['=']
    sep = token_to_id[';']
    sos = token_to_id['<sos>']
    eos = token_to_id['<eos>']
    op1_tok = get_op_token_id(op1, token_to_id, use_opaque)
    op2_tok = get_op_token_id(op2, token_to_id, use_opaque)

    input_tokens = [num(a), num(b), num(c), num(d), num(u)]
    output_tokens = [
        sos,
        num(a), op1_tok, num(b), eq, num(e), sep,
        num(e), op2_tok, num(u), eq, num(f), sep,
        op1_tok, op2_tok,
        eos,
    ]
    return input_tokens, output_tokens


def build_label_only_tokens(example, token_to_id, use_opaque=False):
    """Build label-only output: just <sos> op1 op2 <eos>."""
    op1, op2 = example['op1'], example['op2']
    sos = token_to_id['<sos>']
    eos = token_to_id['<eos>']
    op1_tok = get_op_token_id(op1, token_to_id, use_opaque)
    op2_tok = get_op_token_id(op2, token_to_id, use_opaque)

    input_tokens = [
        token_to_id[str(example['a'])],
        token_to_id[str(example['b'])],
        token_to_id[str(example['c'])],
        token_to_id[str(example['d'])],
        token_to_id[str(example['u'])],
    ]
    output_tokens = [sos, op1_tok, op2_tok, eos]
    return input_tokens, output_tokens


# ---- Dataset class ----

class OperatorDataset(Dataset):
    def __init__(self, data, token_to_id, use_opaque=False, label_only=False):
        self.data = data
        self.token_to_id = token_to_id
        self.use_opaque = use_opaque
        self.label_only = label_only
        self.pad_id = token_to_id['<pad>']

        # Pre-tokenize
        self.tokenized = []
        build_fn = build_label_only_tokens if label_only else build_tokens
        for ex in data:
            inp, out = build_fn(ex, token_to_id, use_opaque)
            self.tokenized.append((inp, out, ex['chain']))

    def __len__(self):
        return len(self.tokenized)

    def __getitem__(self, idx):
        inp, out, chain = self.tokenized[idx]
        return {
            'src': torch.tensor(inp, dtype=torch.long),
            'tgt': torch.tensor(out, dtype=torch.long),
            'chain': chain,
        }


def collate_fn(batch):
    """Collate with padding."""
    pad_id = 0  # PAD_ID
    max_src = max(item['src'].size(0) for item in batch)
    max_tgt = max(item['tgt'].size(0) for item in batch)
    src_list, tgt_list = [], []
    for item in batch:
        src, tgt = item['src'], item['tgt']
        if src.size(0) < max_src:
            src = torch.cat([src, torch.full((max_src - src.size(0),), pad_id, dtype=torch.long)])
        if tgt.size(0) < max_tgt:
            tgt = torch.cat([tgt, torch.full((max_tgt - tgt.size(0),), pad_id, dtype=torch.long)])
        src_list.append(src)
        tgt_list.append(tgt)
    return {
        'src': torch.stack(src_list),
        'tgt': torch.stack(tgt_list),
        'chain': [item['chain'] for item in batch],
    }


# ---- Diagnostic ----

def print_dataset_stats(data, holdout_chain, chain_counts=None):
    """Print dataset statistics for verification."""
    chain_counter = Counter(ex['chain'] for ex in data)

    print(f"\n  Total examples: {len(data)}")
    print(f"  Holdout chain ({holdout_chain}): {chain_counter.get(holdout_chain, 0)} examples")

    # Check marginals
    slot1_counts = Counter(ex['op1'] for ex in data)
    slot2_counts = Counter(ex['op2'] for ex in data)

    print(f"\n  Slot 1 marginals:")
    for op in OP_LIST:
        print(f"    {op} ({OP_NAMES[op]}): {slot1_counts.get(op, 0)}")

    print(f"\n  Slot 2 marginals:")
    for op in OP_LIST:
        print(f"    {op} ({OP_NAMES[op]}): {slot2_counts.get(op, 0)}")

    # Check balance
    s1_vals = [slot1_counts.get(op, 0) for op in OP_LIST]
    s2_vals = [slot2_counts.get(op, 0) for op in OP_LIST]
    s1_std = (max(s1_vals) - min(s1_vals)) / (sum(s1_vals) / len(s1_vals)) if sum(s1_vals) > 0 else 0
    s2_std = (max(s2_vals) - min(s2_vals)) / (sum(s2_vals) / len(s2_vals)) if sum(s2_vals) > 0 else 0
    print(f"\n  Slot 1 max-min spread: {s1_std:.2%}")
    print(f"  Slot 2 max-min spread: {s2_std:.2%}")


# Import OP_NAMES here to avoid circular import
from config import OP_NAMES
