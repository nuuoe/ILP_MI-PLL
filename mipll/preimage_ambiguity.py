"""
Preimage-ambiguity metric for σ : Y × Y → S.

When σ is non-bijective, multiple (y₁, y₂) pairs map to the same bag
label s, making inference of (y₁, y₂) from (s, σ) ambiguous.

    preimage_size(σ, s)              = |{(y₁,y₂) : σ(y₁,y₂) = s}|
    preimage_distribution(σ, Y)      = dict s -> preimage_size
    mean_preimage_observed(σ, bags)  = E_s[preimage_size(σ, s)] over observed s
"""
from collections import Counter
import json
import os
import numpy as np

OPERATORS = {
    'add':      lambda a, b: a + b,
    'multiply': lambda a, b: a * b,
    'xor':      lambda a, b: a ^ b,
    'max':      lambda a, b: max(a, b),
    'min':      lambda a, b: min(a, b),
}


def preimage_distribution(sigma, Y_range=range(10)):
    """Map every feasible s to its preimage size under σ.

    Returns: dict[int, int] keyed by output value s, value = # of (y1,y2) pairs.
    """
    if sigma not in OPERATORS:
        raise ValueError(f'Unknown operator {sigma!r}')
    op = OPERATORS[sigma]
    counts = Counter()
    for y1 in Y_range:
        for y2 in Y_range:
            counts[int(op(y1, y2))] += 1
    return dict(counts)


def preimage_summary(sigma, Y_range=range(10)):
    """Aggregate statistics of preimage sizes under σ over uniform s."""
    dist = preimage_distribution(sigma, Y_range)
    sizes = list(dist.values())
    return {
        'sigma':           sigma,
        'num_feasible_s':  len(dist),
        'preimage_min':    int(min(sizes)),
        'preimage_max':    int(max(sizes)),
        'preimage_mean':   float(np.mean(sizes)),
        'preimage_std':    float(np.std(sizes, ddof=1) if len(sizes) > 1 else 0.0),
        'preimage_median': float(np.median(sizes)),
        # Fraction of feasible s that have a UNIQUE preimage (i.e. σ is locally
        # bijective at s). High = easier CP inference.
        'frac_unique':     float(sum(1 for v in sizes if v == 1) / len(sizes)),
        'distribution':    {str(s): n for s, n in dist.items()},
    }


def mean_preimage_observed(sigma, observed_s, Y_range=range(10)):
    """Average preimage size weighted by the OBSERVED frequency of each s.

    observed_s : iterable of bag-label values seen in the dataset.
    Returns the empirical mean preimage cardinality the learner faces.
    """
    dist = preimage_distribution(sigma, Y_range)
    sizes = [dist.get(int(s), 0) for s in observed_s]
    sizes = [v for v in sizes if v > 0]
    if not sizes:
        return None
    return float(np.mean(sizes))


def emit_preimage_table(out_dir, sigmas=('add', 'multiply', 'xor', 'max'),
                        Y_range=range(10), filename='preimage.json'):
    """Write a JSON summarising preimage ambiguity for the given σ set."""
    os.makedirs(out_dir, exist_ok=True)
    table = {s: preimage_summary(s, Y_range) for s in sigmas}
    with open(os.path.join(out_dir, filename), 'w') as f:
        json.dump(table, f, indent=2)
    return table


if __name__ == '__main__':
    # CLI: print preimage summary for the σ set.
    table = emit_preimage_table('/tmp/preimage_demo')
    print(f"{'σ':<10} {'|S|':>4} {'min':>4} {'max':>4} {'mean':>6} {'frac_unique':>12}")
    for sigma, s in table.items():
        print(f"{sigma:<10} {s['num_feasible_s']:>4} {s['preimage_min']:>4} "
              f"{s['preimage_max']:>4} {s['preimage_mean']:>6.2f} "
              f"{s['frac_unique']:>12.3f}")
