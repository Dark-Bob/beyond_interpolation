"""
Generate coverage study figure: holdout accuracy distribution across all operator pairs.

Reads completed results from results/holdout_*_full_familiar/ and produces a
horizontal bar chart sorted by mean accuracy, with individual seed points overlaid.

Usage:
    python plot_coverage.py [--output figures/coverage.pdf]
"""

import argparse
import json
import os
import glob
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def load_coverage_results(results_dir='results'):
    """Load all full_familiar coverage results, grouped by holdout."""
    holdouts = defaultdict(list)
    pattern = os.path.join(results_dir, 'holdout_*_full_familiar', 'results.json')
    for path in glob.glob(pattern):
        with open(path) as f:
            d = json.load(f)
        holdout = d.get('holdout_chain', '')
        if not holdout:
            # Fallback: parse from dirname
            dirname = os.path.basename(os.path.dirname(path))
            parts = dirname.split('_seed_')
            holdout = parts[0].replace('holdout_', '')
        acc = d.get('final_holdout_accuracy', d.get('best_holdout_accuracy', 0))
        holdouts[holdout].append(acc)
    return holdouts


def plot_coverage(holdouts, output_path, show_canonical=True):
    """Create horizontal bar chart of holdout accuracies."""
    # Compute mean per holdout
    names = []
    means = []
    all_points = []
    for h, accs in holdouts.items():
        names.append(h)
        means.append(np.mean(accs))
        all_points.append(accs)

    # Sort by mean accuracy descending
    order = np.argsort(means)[::-1]
    names = [names[i] for i in order]
    means = [means[i] for i in order]
    all_points = [all_points[i] for i in order]

    canonical = {'^|', '&L', 'R^', 'd|'}

    fig, ax = plt.subplots(figsize=(5, max(4, len(names) * 0.28)))

    y_pos = np.arange(len(names))
    colors = []
    for n in names:
        if show_canonical and n in canonical:
            colors.append('#2171b5')
        else:
            colors.append('#6baed6')

    bars = ax.barh(y_pos, [m * 100 for m in means], height=0.6,
                   color=colors, edgecolor='white', linewidth=0.5)

    # Overlay individual seed points
    for i, pts in enumerate(all_points):
        ax.scatter([p * 100 for p in pts], [i] * len(pts),
                   color='#08306b', s=12, zorder=3, alpha=0.7)

    # Format holdout labels — escape for display
    display_names = []
    for n in names:
        label = n
        if show_canonical and n in canonical:
            label = f'{n} *'
        display_names.append(label)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(display_names, fontsize=8, fontfamily='monospace')
    ax.invert_yaxis()
    ax.set_xlabel('Holdout accuracy (%)')
    ax.set_xlim(0, 100)
    ax.axvline(x=0, color='black', linewidth=0.5)

    # Add KRR baseline reference (best across any holdout = 18.2%)
    ax.axvline(x=18.2, color='red', linewidth=1, linestyle='--', alpha=0.7)
    ax.text(19.0, len(names) - 0.5, 'KRR best\n(18.2%)', fontsize=7, color='red', va='bottom')

    n_holdouts = len(names)
    n_runs = sum(len(pts) for pts in all_points)
    overall_mean = np.mean(means) * 100
    above_10 = sum(1 for m in means if m > 0.10)

    ax.set_title(f'Holdout accuracy by operator pair ({n_holdouts} pairs)',
                 fontsize=9)

    if show_canonical:
        ax.annotate('* = case-study holdout', xy=(0.98, 0.02),
                    xycoords='axes fraction', ha='right', va='bottom',
                    fontsize=7, color='#2171b5')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    print(f'Saved: {output_path}  ({n_holdouts} holdouts, {n_runs} runs)')
    plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='figures/coverage.pdf')
    parser.add_argument('--results_dir', default='results')
    args = parser.parse_args()

    holdouts = load_coverage_results(args.results_dir)
    if not holdouts:
        print('No coverage results found.')
    else:
        plot_coverage(holdouts, args.output)
