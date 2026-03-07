"""
Baselines for the balanced symbolic operator benchmark.

5 baselines:
1. Transformer, full derivation (handled by train.py)
2. Transformer, label-only (handled by train.py --label_only)
3. MLP on numeric input
4. KNN / KRR
5. Learned operator-table enumerator
"""

import os
import json
import argparse
import random
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import (
    N, MASK, OPERATORS, OP_LIST, ALL_CHAINS, NUM_OPS,
    DEFAULT_HOLDOUTS, DEFAULT_SEEDS,
    DEFAULT_NUM_TRAIN_PER_CHAIN, DEFAULT_NUM_TEST_PER_CHAIN,
    safe_chain_name,
)
from data import (
    generate_balanced_dataset, generate_test_dataset, find_valid_chains,
)
from model import MLPBaseline


# ---- KNN / KRR ----

def run_knn(train_data, test_data, holdout_chain, k_values=[1, 3, 5, 11, 21]):
    """KNN baseline on raw (a, b, c, d, u) features."""
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.metrics import accuracy_score

    X_train = np.array([[ex['a'], ex['b'], ex['c'], ex['d'], ex['u']] for ex in train_data])
    y_train = np.array([ex['chain'] for ex in train_data])

    holdout_test = [ex for ex in test_data if ex['chain'] == holdout_chain]
    seen_test = [ex for ex in test_data if ex['chain'] != holdout_chain]

    X_holdout = np.array([[ex['a'], ex['b'], ex['c'], ex['d'], ex['u']] for ex in holdout_test])
    y_holdout = np.array([ex['chain'] for ex in holdout_test])

    X_seen = np.array([[ex['a'], ex['b'], ex['c'], ex['d'], ex['u']] for ex in seen_test])
    y_seen = np.array([ex['chain'] for ex in seen_test])

    results = {}
    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
        knn.fit(X_train, y_train)

        acc_seen = accuracy_score(y_seen, knn.predict(X_seen)) if len(X_seen) > 0 else 0
        acc_holdout = accuracy_score(y_holdout, knn.predict(X_holdout)) if len(X_holdout) > 0 else 0

        results[k] = {'seen': acc_seen, 'holdout': acc_holdout}
        print(f"  KNN (k={k}): seen={acc_seen:.1%}, holdout={acc_holdout:.1%}")

    return results


def run_krr(train_data, test_data, holdout_chain, max_train=5000):
    """Kernel Ridge Regression baseline."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import accuracy_score

    if len(train_data) > max_train:
        indices = np.random.choice(len(train_data), max_train, replace=False)
        train_sub = [train_data[i] for i in indices]
    else:
        train_sub = train_data

    le = LabelEncoder()
    le.fit(ALL_CHAINS)

    X_train = np.array([[ex['a'], ex['b'], ex['c'], ex['d'], ex['u']] for ex in train_sub], dtype=np.float64)
    y_train = le.transform([ex['chain'] for ex in train_sub])

    holdout_test = [ex for ex in test_data if ex['chain'] == holdout_chain]
    X_holdout = np.array([[ex['a'], ex['b'], ex['c'], ex['d'], ex['u']] for ex in holdout_test], dtype=np.float64)
    y_holdout = le.transform([ex['chain'] for ex in holdout_test])

    # Normalize
    mu, sigma = X_train.mean(0), X_train.std(0) + 1e-8
    X_train_n = (X_train - mu) / sigma
    X_holdout_n = (X_holdout - mu) / sigma

    best_acc, best_cfg = 0, ""
    for alpha in [0.1, 1.0, 10.0]:
        for gamma in [0.01, 0.1, 1.0]:
            krr = KernelRidge(alpha=alpha, kernel='rbf', gamma=gamma)
            krr.fit(X_train_n, y_train)
            pred = np.clip(np.round(krr.predict(X_holdout_n)), 0, len(ALL_CHAINS)-1).astype(int)
            acc = accuracy_score(y_holdout, pred)
            cfg = f"alpha={alpha},gamma={gamma}"
            if acc > best_acc:
                best_acc, best_cfg = acc, cfg
            print(f"  KRR ({cfg}): holdout={acc:.1%}")

    print(f"  Best KRR: {best_cfg} holdout={best_acc:.1%}")
    return {'best_accuracy': best_acc, 'best_config': best_cfg}


# ---- Learned Operator Tables ----

def run_learned_operator_tables(train_data, test_data, holdout_chain):
    """Learn operator truth tables from training data, compose at test time."""
    # Build truth tables from training data
    op_tables = {op: {} for op in OP_LIST}  # op -> {(x, y) -> output}

    for ex in train_data:
        a, b, c, d = ex['a'], ex['b'], ex['c'], ex['d']
        op1, op2 = ex['op1'], ex['op2']
        e = OPERATORS[op1](a, b)

        # Record op1 table: (a, b) -> e
        key = (a, b)
        if key not in op_tables[op1]:
            op_tables[op1][key] = Counter()
        op_tables[op1][key][e] += 1

        # Record op2 table: (e, c) -> d
        key2 = (e, c)
        if key2 not in op_tables[op2]:
            op_tables[op2][key2] = Counter()
        op_tables[op2][key2][d] += 1

    # Convert to most-common
    learned = {op: {k: v.most_common(1)[0][0] for k, v in table.items()}
               for op, table in op_tables.items()}

    # Test: enumerate all chains using learned tables
    holdout_test = [ex for ex in test_data if ex['chain'] == holdout_chain]
    correct = 0
    for ex in holdout_test:
        a, b, c, d = ex['a'], ex['b'], ex['c'], ex['d']
        found = None
        for op1 in OP_LIST:
            if (a, b) in learned[op1]:
                e_pred = learned[op1][(a, b)]
                for op2 in OP_LIST:
                    if (e_pred, c) in learned[op2]:
                        if learned[op2][(e_pred, c)] == d:
                            found = op1 + op2
                            break
            if found:
                break
        if found == holdout_chain:
            correct += 1

    acc = correct / len(holdout_test) if holdout_test else 0
    print(f"  Learned operator tables: {acc:.1%} ({correct}/{len(holdout_test)})")
    return acc


# ---- MLP Baseline ----

def run_mlp(train_data, test_data, holdout_chain, seed=42, epochs=100, batch_size=256):
    """MLP baseline: (a, b, c, d, u) -> chain prediction."""
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import accuracy_score

    torch.manual_seed(seed)
    device = torch.device("mps") if torch.backends.mps.is_available() else \
             torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    le = LabelEncoder()
    le.fit(ALL_CHAINS)

    X_train = torch.tensor([[ex['a'], ex['b'], ex['c'], ex['d'], ex['u']] for ex in train_data], dtype=torch.float32)
    y_train = torch.tensor(le.transform([ex['chain'] for ex in train_data]), dtype=torch.long)

    holdout_test = [ex for ex in test_data if ex['chain'] == holdout_chain]
    X_holdout = torch.tensor([[ex['a'], ex['b'], ex['c'], ex['d'], ex['u']] for ex in holdout_test], dtype=torch.float32)
    y_holdout_np = le.transform([ex['chain'] for ex in holdout_test])

    # Normalize
    mu = X_train.mean(0)
    sigma = X_train.std(0) + 1e-8
    X_train = (X_train - mu) / sigma
    X_holdout = (X_holdout - mu) / sigma

    dataset = TensorDataset(X_train, y_train)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = MLPBaseline(num_classes=len(ALL_CHAINS)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_acc = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        if epoch % 20 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                pred = model(X_holdout.to(device)).argmax(dim=-1).cpu().numpy()
            acc = accuracy_score(y_holdout_np, pred)
            if acc > best_acc:
                best_acc = acc
            print(f"  MLP epoch {epoch}: holdout={acc:.1%}")

    print(f"  MLP best holdout: {best_acc:.1%}")
    return best_acc


# ---- Symbolic Oracle ----

def run_symbolic_oracle(test_data, holdout_chain):
    """Upper bound: enumerate all chains for each example."""
    holdout_test = [ex for ex in test_data if ex['chain'] == holdout_chain]
    correct = 0
    for ex in holdout_test:
        valid = find_valid_chains(ex['a'], ex['b'], ex['c'], ex['d'])
        if len(valid) == 1 and valid[0] == (ex['op1'], ex['op2']):
            correct += 1
    acc = correct / len(holdout_test) if holdout_test else 0
    print(f"  Symbolic oracle: {acc:.1%}")
    return acc


# ---- Main ----

def main():
    parser = argparse.ArgumentParser(description="Run all baselines")
    parser.add_argument("--num_train_per_chain", type=int, default=DEFAULT_NUM_TRAIN_PER_CHAIN)
    parser.add_argument("--num_test_per_chain", type=int, default=DEFAULT_NUM_TEST_PER_CHAIN)
    parser.add_argument("--holdout", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="results/baselines")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    holdouts = [args.holdout] if args.holdout else DEFAULT_HOLDOUTS
    os.makedirs(args.output_dir, exist_ok=True)

    for holdout in holdouts:
        print(f"\n{'='*60}")
        print(f"BASELINES FOR HOLDOUT: {holdout}")
        print(f"{'='*60}")

        total_train = args.num_train_per_chain * (NUM_OPS * NUM_OPS - 1)
        train_data, _ = generate_balanced_dataset(total_train, holdout, seed=args.seed)
        test_data = generate_test_dataset(args.num_test_per_chain, ALL_CHAINS, seed=args.seed + 50000)

        results = {'holdout': holdout, 'seed': args.seed}

        print("\n--- Symbolic Oracle ---")
        results['oracle'] = run_symbolic_oracle(test_data, holdout)

        print("\n--- Learned Operator Tables ---")
        results['learned_tables'] = run_learned_operator_tables(train_data, test_data, holdout)

        print("\n--- KNN ---")
        results['knn'] = run_knn(train_data, test_data, holdout)

        print("\n--- Kernel Ridge Regression ---")
        results['krr'] = run_krr(train_data, test_data, holdout)

        print("\n--- MLP ---")
        results['mlp'] = run_mlp(train_data, test_data, holdout, seed=args.seed)

        # Summary
        print(f"\n{'='*60}")
        print(f"SUMMARY: holdout={holdout}")
        print(f"{'='*60}")
        print(f"  Symbolic oracle:       {results['oracle']:.1%}")
        print(f"  Learned op tables:     {results['learned_tables']:.1%}")
        print(f"  KNN (k=5):             {results['knn'].get(5, {}).get('holdout', 0):.1%}")
        print(f"  KRR best:              {results['krr']['best_accuracy']:.1%}")
        print(f"  MLP:                   {results['mlp']:.1%}")
        print(f"  Random guess:          {1/49:.1%}")

        out_file = os.path.join(args.output_dir, f"baselines_{safe_chain_name(holdout)}.json")
        with open(out_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"  Saved to {out_file}")


if __name__ == "__main__":
    main()
