"""
Mechanistic interpretability for the symbolic operator benchmark.

Five analyses paralleling the CA paper's circuit extraction:
1. Position-specific probes — where is operator info in the network?
2. Cross-attention analysis — how does the decoder read the encoder?
3. Head-level ablation — which attention heads are critical?
4. Input corruption sensitivity — causal test of which inputs matter
5. Logit lens — when do operator predictions emerge?

Usage:
    python3 mech_interp.py --model_dir results/holdout_xor_or_seed_42_full_familiar \
                           --holdout "^|" --seed 42
"""

import os
import json
import argparse
import random
from collections import defaultdict
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from config import (
    OPERATORS, OP_LIST, ALL_CHAINS, N, NUM_OPS,
    DEFAULT_EMBEDDING_DIM, DEFAULT_NUM_HEADS, DEFAULT_NUM_LAYERS,
    DEFAULT_FEEDFORWARD_DIM, DEFAULT_DROPOUT,
)
from data import (
    build_vocab, generate_test_dataset, generate_balanced_dataset,
    OperatorDataset, collate_fn, build_tokens,
)
from model import SimpleTransformer
from train import evaluate, extract_chain


# ---- Constants ----
# Decoder target: [<sos>, a, op1, b, =, e, ;, e, op2, u, =, f, ;, op1, op2, <eos>]
# Decoder INPUT positions (tgt[:, :-1]) that predict each key token:
DEC_PRED = {'op1': 1, 'e': 4, 'op2': 7, 'f': 10}
ENC_POS_NAMES = ['a', 'b', 'c', 'd', 'u']


# ---- Helpers ----

@contextmanager
def capture_attention(model):
    """Temporarily patch attention modules to capture weight matrices.

    Yields a dict mapping names to attention tensors:
      enc_self_{i}:  (batch, num_heads, src_len, src_len)
      dec_cross_{i}: (batch, num_heads, tgt_len, src_len)
    """
    attn_maps = {}
    originals = {}

    modules_to_patch = []
    for i, layer in enumerate(model.encoder.layers):
        modules_to_patch.append((f'enc_self_{i}', layer.self_attn))
    for i, layer in enumerate(model.decoder.layers):
        modules_to_patch.append((f'dec_cross_{i}', layer.multihead_attn))

    for name, module in modules_to_patch:
        orig = module.forward
        originals[name] = (module, orig)

        def make_wrapper(original_fn, map_name):
            def wrapper(*args, **kwargs):
                kwargs['need_weights'] = True
                kwargs['average_attn_weights'] = False
                result = original_fn(*args, **kwargs)
                attn_maps[map_name] = result[1].detach().cpu()
                return result
            return wrapper

        module.forward = make_wrapper(orig, name)

    try:
        yield attn_maps
    finally:
        for name, (module, orig) in originals.items():
            module.forward = orig


def collect_states(model, data, token_to_id, device, use_opaque=False, max_n=5000):
    """Collect hidden states at every layer + ground truth labels."""
    dataset = OperatorDataset(data[:max_n], token_to_id, use_opaque=use_opaque)
    loader = DataLoader(dataset, batch_size=64, collate_fn=collate_fn)

    all_states = defaultdict(list)
    labels = {'op1': [], 'op2': [], 'e': [], 'f': []}

    model.eval()
    idx = 0
    with torch.no_grad():
        for batch in loader:
            src = batch['src'].to(device)
            tgt = batch['tgt'].to(device)
            states = model.get_hidden_states(src, tgt[:, :-1])
            for key, val in states.items():
                all_states[key].append(val.cpu())
            for i in range(src.size(0)):
                if idx < len(data[:max_n]):
                    ex = data[idx]
                    labels['op1'].append(OP_LIST.index(ex['op1']))
                    labels['op2'].append(OP_LIST.index(ex['op2']))
                    labels['e'].append(ex['e'])
                    labels['f'].append(ex['f'])
                    idx += 1

    for key in all_states:
        all_states[key] = torch.cat(all_states[key], dim=0)
    for key in labels:
        labels[key] = np.array(labels[key])

    return dict(all_states), labels


# ---- Analysis 1: Position-Specific Probes ----

def run_position_probes(model, train_data, test_data, token_to_id, device,
                        use_opaque=False):
    """Probe each encoder position and key decoder positions for op1, op2, e.

    Unlike mean-pooling, this reveals WHERE information lives in the sequence.
    """
    print("\n=== Position-Specific Probes ===")

    train_states, train_labels = collect_states(
        model, train_data, token_to_id, device, use_opaque, max_n=5000)
    test_states, test_labels = collect_states(
        model, test_data, token_to_id, device, use_opaque, max_n=2000)

    results = {'encoder': {}, 'decoder': {}, 'mean_pooled': {}}

    enc_layers = sorted(k for k in train_states if k.startswith('encoder'))
    dec_layers = sorted(k for k in train_states if k.startswith('decoder'))

    # --- Encoder: probe each of 5 positions ---
    for layer in enc_layers:
        layer_results = {}
        for pos in range(5):
            pos_name = f'pos_{pos}_{ENC_POS_NAMES[pos]}'
            train_feat = train_states[layer][:, pos, :].numpy()
            test_feat = test_states[layer][:, pos, :].numpy()

            pos_results = {}
            for target in ['op1', 'op2']:
                probe = LogisticRegression(max_iter=2000, C=1.0)
                probe.fit(train_feat, train_labels[target])
                acc = accuracy_score(test_labels[target], probe.predict(test_feat))
                pos_results[target] = round(acc, 4)

            # Probe for e (64 classes) — the model must compute e = op1(a,b)
            probe = LogisticRegression(max_iter=2000, C=1.0, solver='lbfgs')
            probe.fit(train_feat, train_labels['e'])
            acc = accuracy_score(test_labels['e'], probe.predict(test_feat))
            pos_results['e'] = round(acc, 4)

            layer_results[pos_name] = pos_results

        # Also include mean-pooled for comparison with prior results
        train_mean = train_states[layer].mean(dim=1).numpy()
        test_mean = test_states[layer].mean(dim=1).numpy()
        mean_res = {}
        for target in ['op1', 'op2']:
            probe = LogisticRegression(max_iter=2000, C=1.0)
            probe.fit(train_mean, train_labels[target])
            acc = accuracy_score(test_labels[target], probe.predict(test_mean))
            mean_res[target] = round(acc, 4)
        layer_results['mean_pooled'] = mean_res

        results['encoder'][layer] = layer_results

        # Print summary for this layer
        best_op1 = max((layer_results[f'pos_{p}_{ENC_POS_NAMES[p]}']['op1'], p)
                       for p in range(5))
        best_op2 = max((layer_results[f'pos_{p}_{ENC_POS_NAMES[p]}']['op2'], p)
                       for p in range(5))
        print(f"  {layer}: best op1={best_op1[0]:.1%} (pos {best_op1[1]}={ENC_POS_NAMES[best_op1[1]]}), "
              f"best op2={best_op2[0]:.1%} (pos {best_op2[1]}={ENC_POS_NAMES[best_op2[1]]}), "
              f"mean_pooled op1={mean_res['op1']:.1%} op2={mean_res['op2']:.1%}")

    # --- Decoder: probe key positions for their respective targets ---
    for layer in dec_layers:
        layer_results = {}
        for target_name, dec_pos in DEC_PRED.items():
            train_feat = train_states[layer][:, dec_pos, :].numpy()
            test_feat = test_states[layer][:, dec_pos, :].numpy()

            y_train = train_labels[target_name]
            y_test = test_labels[target_name]
            n_classes = len(set(y_train))

            probe = LogisticRegression(max_iter=2000, C=1.0, solver='lbfgs')
            probe.fit(train_feat, y_train)
            acc = accuracy_score(y_test, probe.predict(test_feat))
            layer_results[target_name] = round(acc, 4)

        results['decoder'][layer] = layer_results
        print(f"  {layer}: " + ", ".join(
            f"{k}={v:.1%}" for k, v in layer_results.items()))

    return results


# ---- Analysis 2: Cross-Attention Analysis ----

def run_attention_analysis(model, data, token_to_id, device, use_opaque=False,
                           max_n=1000):
    """Extract decoder cross-attention patterns at key output positions.

    Shows which encoder positions the decoder attends to when predicting
    each operator and intermediate value.
    """
    print("\n=== Cross-Attention Analysis ===")

    dataset = OperatorDataset(data[:max_n], token_to_id, use_opaque=use_opaque)
    loader = DataLoader(dataset, batch_size=64, collate_fn=collate_fn)

    # Accumulate cross-attention weights
    cross_attn_accum = defaultdict(list)

    model.eval()
    with torch.no_grad():
        for batch in loader:
            src = batch['src'].to(device)
            tgt = batch['tgt'].to(device)

            with capture_attention(model) as attn_maps:
                model.get_hidden_states(src, tgt[:, :-1])

            for name, weights in attn_maps.items():
                if 'cross' in name:
                    cross_attn_accum[name].append(weights)

    results = {}
    for layer_name in sorted(cross_attn_accum):
        # Stack: (total_examples, num_heads, tgt_len, src_len)
        stacked = torch.cat(cross_attn_accum[layer_name], dim=0)
        mean_attn = stacked.mean(dim=0)  # (num_heads, tgt_len, src_len)
        num_heads = mean_attn.size(0)

        layer_results = {}
        for target_name, dec_pos in DEC_PRED.items():
            head_results = {}
            for h in range(num_heads):
                attn_dist = mean_attn[h, dec_pos, :5]  # attention over 5 encoder positions
                head_results[f'head_{h}'] = {
                    ENC_POS_NAMES[i]: round(attn_dist[i].item(), 4)
                    for i in range(5)
                }
            # Also compute head-averaged attention
            avg_dist = mean_attn[:, dec_pos, :5].mean(dim=0)
            head_results['avg'] = {
                ENC_POS_NAMES[i]: round(avg_dist[i].item(), 4)
                for i in range(5)
            }
            layer_results[f'predicting_{target_name}'] = head_results

        results[layer_name] = layer_results

        # Print summary: which encoder positions get most attention at each prediction
        for target_name in DEC_PRED:
            avg = layer_results[f'predicting_{target_name}']['avg']
            top = sorted(avg.items(), key=lambda x: x[1], reverse=True)[:2]
            top_str = ", ".join(f"{k}={v:.2f}" for k, v in top)
            print(f"  {layer_name} → {target_name}: top attention = {top_str}")

    return results


# ---- Analysis 3: Head-Level Ablation ----

def run_head_ablation(model, test_data, holdout_chain, token_to_id, device,
                      use_opaque=False):
    """Zero individual attention heads and measure impact on accuracy.

    Tests encoder self-attention and decoder cross-attention heads separately.
    """
    print("\n=== Head-Level Ablation ===")

    vocab, _, id_to_token = build_vocab(use_opaque)
    dataset = OperatorDataset(test_data, token_to_id, use_opaque=use_opaque)
    loader = DataLoader(dataset, batch_size=64, collate_fn=collate_fn)
    sos_id = token_to_id['<sos>']
    eos_id = token_to_id['<eos>']

    # Baseline accuracy
    baseline_accs = evaluate(model, loader, device, id_to_token, OP_LIST,
                             sos_id, eos_id, use_opaque=use_opaque)
    baseline_overall = sum(baseline_accs.values()) / len(baseline_accs)
    baseline_holdout = baseline_accs.get(holdout_chain, 0)
    print(f"  Baseline: overall={baseline_overall:.1%}, holdout={baseline_holdout:.1%}")

    results = {
        'baseline_overall': round(baseline_overall, 4),
        'baseline_holdout': round(baseline_holdout, 4),
        'heads': {},
    }

    embed_dim = model.embedding_dim
    num_heads = len(model.encoder.layers[0].self_attn.in_proj_weight) // (3 * embed_dim)
    # Safer: use the model's num_heads from the layer config
    num_heads = DEFAULT_NUM_HEADS
    head_dim = embed_dim // num_heads

    def ablate_and_eval(attn_module, head_idx, name):
        """Zero one head's out_proj columns, eval, restore."""
        start = head_idx * head_dim
        end = (head_idx + 1) * head_dim

        # Save and zero
        orig_weight = attn_module.out_proj.weight.data[:, start:end].clone()
        attn_module.out_proj.weight.data[:, start:end] = 0

        accs = evaluate(model, loader, device, id_to_token, OP_LIST,
                        sos_id, eos_id, use_opaque=use_opaque)
        overall = sum(accs.values()) / len(accs)
        holdout = accs.get(holdout_chain, 0)
        drop = baseline_overall - overall

        # Restore
        attn_module.out_proj.weight.data[:, start:end] = orig_weight

        results['heads'][name] = {
            'overall': round(overall, 4),
            'holdout': round(holdout, 4),
            'drop': round(drop, 4),
        }
        marker = " ***" if drop > 0.05 else ""
        print(f"  {name}: overall={overall:.1%} (drop {drop:.1%}), "
              f"holdout={holdout:.1%}{marker}")

    # Encoder self-attention heads
    for layer_idx, layer in enumerate(model.encoder.layers):
        for h in range(num_heads):
            ablate_and_eval(layer.self_attn, h, f'enc_self_{layer_idx}_head_{h}')

    # Decoder cross-attention heads
    for layer_idx, layer in enumerate(model.decoder.layers):
        for h in range(num_heads):
            ablate_and_eval(layer.multihead_attn, h, f'dec_cross_{layer_idx}_head_{h}')

    return results


# ---- Analysis 4: Input Corruption Sensitivity ----

def run_input_corruption(model, data, token_to_id, id_to_token, device,
                         use_opaque=False, num_examples=300):
    """Corrupt each input position independently and measure prediction change.

    If corrupting position p changes the predicted operator, that position
    causally influences that prediction. Expected:
      - Positions 0,1 (a,b) → op1 changes (a,b determine e = op1(a,b))
      - Positions 2,3 (c,d) → op2 changes (d = op2(e,c))
      - Position 4 (u) → no change (u only used in decoder output)
    """
    print("\n=== Input Corruption Sensitivity ===")

    sos_id = token_to_id['<sos>']
    eos_id = token_to_id['<eos>']
    examples = data[:num_examples]

    # Build input tensors
    all_inputs = []
    for ex in examples:
        inp, _ = build_tokens(ex, token_to_id, use_opaque)
        all_inputs.append(inp)
    src = torch.tensor(all_inputs, dtype=torch.long, device=device)

    # Get baseline predictions
    model.eval()
    with torch.no_grad():
        gen = model.generate(src, sos_id, eos_id)
    baselines = [extract_chain(gen[i], id_to_token, OP_LIST) for i in range(len(examples))]

    # Count valid baseline predictions
    valid_mask = [b is not None and len(b) == 2 for b in baselines]
    n_valid = sum(valid_mask)
    print(f"  Valid baseline predictions: {n_valid}/{len(examples)}")

    results = {}
    rng = random.Random(42)

    for pos in range(5):
        # Corrupt this position with a random number
        corrupted = []
        for i, inp in enumerate(all_inputs):
            inp_c = list(inp)
            new_val = rng.randint(0, N - 1)
            new_tok = token_to_id[str(new_val)]
            while new_tok == inp_c[pos]:
                new_val = rng.randint(0, N - 1)
                new_tok = token_to_id[str(new_val)]
            inp_c[pos] = new_tok
            corrupted.append(inp_c)

        src_c = torch.tensor(corrupted, dtype=torch.long, device=device)
        with torch.no_grad():
            gen_c = model.generate(src_c, sos_id, eos_id)

        op1_changed, op2_changed, both_changed = 0, 0, 0
        for i in range(len(examples)):
            if not valid_mask[i]:
                continue
            pred = extract_chain(gen_c[i], id_to_token, OP_LIST)
            c1 = pred is None or pred[0] != baselines[i][0]
            c2 = pred is None or pred[1] != baselines[i][1]
            op1_changed += c1
            op2_changed += c2
            both_changed += (c1 and c2)

        pos_name = f'pos_{pos}_{ENC_POS_NAMES[pos]}'
        results[pos_name] = {
            'op1_changed': round(op1_changed / n_valid, 4) if n_valid > 0 else 0,
            'op2_changed': round(op2_changed / n_valid, 4) if n_valid > 0 else 0,
            'both_changed': round(both_changed / n_valid, 4) if n_valid > 0 else 0,
        }
        print(f"  Corrupt {pos_name}: op1 changed {op1_changed/n_valid:.1%}, "
              f"op2 changed {op2_changed/n_valid:.1%}")

    return results


# ---- Analysis 5: Logit Lens ----

def run_logit_lens(model, data, token_to_id, device, use_opaque=False,
                   max_n=2000):
    """Apply output projection at each decoder layer to see when predictions emerge.

    Parallels the CA paper's logit lens showing XOR computed at layer 1.
    """
    print("\n=== Logit Lens ===")

    # Pre-compute target token IDs at key positions
    target_tokens = {name: [] for name in DEC_PRED}
    for ex in data[:max_n]:
        _, out = build_tokens(ex, token_to_id, use_opaque)
        # out: [<sos>, a, op1, b, =, e, ;, e, op2, u, =, f, ;, op1, op2, <eos>]
        target_tokens['op1'].append(out[2])
        target_tokens['e'].append(out[5])
        target_tokens['op2'].append(out[8])
        target_tokens['f'].append(out[11])

    dataset = OperatorDataset(data[:max_n], token_to_id, use_opaque=use_opaque)
    loader = DataLoader(dataset, batch_size=64, collate_fn=collate_fn)

    dec_layers = ['decoder_embedding', 'decoder_layer_0', 'decoder_layer_1']
    correct = {layer: {t: 0 for t in DEC_PRED} for layer in dec_layers}
    total = 0

    model.eval()
    idx = 0
    with torch.no_grad():
        for batch in loader:
            src = batch['src'].to(device)
            tgt = batch['tgt'].to(device)
            bs = src.size(0)
            states = model.get_hidden_states(src, tgt[:, :-1])

            for layer in dec_layers:
                for target_name, dec_pos in DEC_PRED.items():
                    hidden = states[layer][:, dec_pos, :]  # (bs, 64), on device
                    logits = model.output_projection(hidden)
                    predicted = logits.argmax(dim=-1).cpu()
                    tgt_tok = torch.tensor(
                        target_tokens[target_name][idx:idx + bs], dtype=torch.long)
                    correct[layer][target_name] += (predicted == tgt_tok).sum().item()

            total += bs
            idx += bs

    results = {}
    for layer in dec_layers:
        results[layer] = {
            t: round(correct[layer][t] / total, 4) for t in DEC_PRED
        }
        vals = results[layer]
        print(f"  {layer}: " + ", ".join(f"{k}={v:.1%}" for k, v in vals.items()))

    return results


# ---- Main ----

def main():
    parser = argparse.ArgumentParser(description="Mechanistic interpretability analysis")
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--holdout", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--opaque_model_dir", type=str, default=None,
                        help="(unused, kept for CLI compatibility)")
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("mps") if torch.backends.mps.is_available() else \
             torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    output_dir = args.output_dir or args.model_dir
    os.makedirs(output_dir, exist_ok=True)

    # Load model
    vocab, token_to_id, id_to_token = build_vocab(use_opaque=False)
    model = SimpleTransformer(
        vocab_size=len(vocab), pad_id=token_to_id['<pad>'],
        embedding_dim=DEFAULT_EMBEDDING_DIM, num_heads=DEFAULT_NUM_HEADS,
        num_layers=DEFAULT_NUM_LAYERS, feedforward_dim=DEFAULT_FEEDFORWARD_DIM,
        dropout=DEFAULT_DROPOUT,
    ).to(device)

    checkpoint = os.path.join(args.model_dir, "best_model.pt")
    if not os.path.exists(checkpoint):
        checkpoint = os.path.join(args.model_dir, "final_model.pt")
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))
    model.eval()
    print(f"Loaded model from {checkpoint}")

    # Generate probe training data (separate seed from training)
    random.seed(args.seed + 80000)
    probe_train = generate_test_dataset(150, ALL_CHAINS, seed=args.seed + 80000)
    random.shuffle(probe_train)

    # Generate test data
    test_data = generate_test_dataset(100, ALL_CHAINS, seed=args.seed + 90000)

    print(f"Probe training data: {len(probe_train)} examples")
    print(f"Test data: {len(test_data)} examples")
    print(f"Holdout chain: {args.holdout}")

    all_results = {}

    # 1. Position-specific probes
    all_results['position_probes'] = run_position_probes(
        model, probe_train, test_data, token_to_id, device)

    # 2. Cross-attention analysis
    all_results['attention'] = run_attention_analysis(
        model, test_data, token_to_id, device)

    # 3. Head-level ablation
    all_results['head_ablation'] = run_head_ablation(
        model, test_data, args.holdout, token_to_id, device)

    # 4. Input corruption sensitivity
    all_results['input_corruption'] = run_input_corruption(
        model, test_data, token_to_id, id_to_token, device)

    # 5. Logit lens
    all_results['logit_lens'] = run_logit_lens(
        model, test_data, token_to_id, device)

    # Save
    out_path = os.path.join(output_dir, "mech_interp_results.json")
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll results saved to {out_path}")


if __name__ == "__main__":
    main()
