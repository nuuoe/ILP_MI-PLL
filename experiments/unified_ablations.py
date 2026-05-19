"""
Unified-model ablations across aggregation operators.

For each operator, run four ablations: full, no_cp, no_tp, baseline_op.
Loss is the four-term loss:
    L = CE(bag, true) + Constraint + |s_CP − s_TP|² + CP_conf
with weights (1.0, 1.0, 0.5, 0.05). Auxiliary cp_entropy / ilp regularisers
are disabled.

Ablations:
    full         : all four loss terms active.
    no_cp        : CP frozen uniform; TP runs on uniform CP.
    no_tp        : TP enforcement disabled (constraint + cp_tp weights = 0).
    baseline_op  : bag-CE only (no semantic loss terms).

Metrics: BagAcc, InstAcc, Constraint, Bag-Constraint, Bag-Inst.
Aggregate over 20 seeds.

Output: results/figures/unified_ablations/{json,md}.
"""
# --- repo bootstrap (auto-injected by reorg) ---
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.dirname(_HERE)
_sys.path.insert(0, _os.path.join(_ROOT, 'mipll'))
_sys.path.insert(0, _os.path.join(_ROOT, 'alphailp'))
_sys.path.insert(0, _os.path.join(_ROOT, 'alphailp', 'src'))
_os.chdir(_ROOT)
# --- end bootstrap ---

import os
import sys
import json
import argparse
import random
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms

import dataset_utils
sys.modules['__main__'].addition = dataset_utils.addition
sys.modules['__main__'].multiplication = dataset_utils.multiplication
sys.modules['__main__'].xor_operation = dataset_utils.xor_operation
sys.modules['__main__'].TRANSITION_FUNCTIONS = dataset_utils.TRANSITION_FUNCTIONS
sys.modules['__main__'].MNISTMIPLLDataset = dataset_utils.MNISTMIPLLDataset

from dataset_utils import MNISTMIPLLDataset
from mipll_unified_framework import UnifiedMIPLLFramework, comprehensive_evaluation

DATASET_MAX_LABEL = {'add': 18, 'multiply': 81, 'xor': 15}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Algorithm 1 weights.  All three ablations use the same set; ablations
# differ only by mode / disable_cp / zeroing select weights.
PAPER_WEIGHTS = {
    'constraint':    1.0,
    'cp_tp':         0.5,
    'cp_confidence': 0.05,
    # cp_entropy and ilp gated off below.
    'cp_entropy':    0.0,
    'ilp':           0.0,
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--tasks',      nargs='+', default=['add', 'multiply', 'xor'])
    p.add_argument('--ablations',  nargs='+',
                   default=['full', 'no_cp', 'no_tp', 'baseline_op'])
    p.add_argument('--epochs',     type=int, default=15)
    p.add_argument('--train-n',    type=int, default=2000)
    p.add_argument('--val-n',      type=int, default=500)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr',         type=float, default=1e-3)
    p.add_argument('--num-seeds',  type=int, default=20)  # 20 runs
    p.add_argument('--save-dir',   type=str,
                   default='results/figures/unified_ablations')
    return p.parse_args()


def make_loaders(task, train_n, val_n, batch_size):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_ds = MNISTMIPLLDataset(root='data', train=True, transition_fn=task,
                                 noise_ratio=0.3, num_candidate_labels=3,
                                 transform=transform)
    val_ds   = MNISTMIPLLDataset(root='data', train=False, transition_fn=task,
                                 noise_ratio=0.3, num_candidate_labels=3,
                                 transform=transform)
    train_loader = DataLoader(Subset(train_ds, range(min(train_n, len(train_ds)))),
                              batch_size=batch_size, shuffle=True,
                              collate_fn=MNISTMIPLLDataset.collate_fn,
                              num_workers=0)
    val_loader   = DataLoader(Subset(val_ds, range(min(val_n, len(val_ds)))),
                              batch_size=batch_size, shuffle=False,
                              collate_fn=MNISTMIPLLDataset.collate_fn,
                              num_workers=0)
    return train_loader, val_loader


def build_model_for_ablation(ablation, max_label):
    """Return (model, fixed_operator_for_forward, mode_for_forward).

    Each ablation maps to flags on UnifiedMIPLLFramework. The
    the four-term Algorithm 1 loss is enforced via enable_cp_entropy_loss
    and enable_ilp_loss = False, plus cp_tp_distance='l2'.
    """
    if ablation == 'full':
        weights = dict(PAPER_WEIGHTS)
    elif ablation == 'no_cp':
        weights = dict(PAPER_WEIGHTS)
    elif ablation == 'no_tp':
        # Disable TP-enforcing terms: constraint and cp_tp_consistency.
        weights = dict(PAPER_WEIGHTS)
        weights['constraint'] = 0.0
        weights['cp_tp']      = 0.0
    elif ablation == 'baseline_op':
        # No semantic structure beyond bag-level CE.
        weights = {k: 0.0 for k in PAPER_WEIGHTS}
    else:
        raise ValueError(f'Unknown ablation: {ablation}')

    model = UnifiedMIPLLFramework(
        max_label=max_label,
        use_learnable_tp=False,                 # σ known when needed
        disable_cp=(ablation == 'no_cp'),
        loss_weights=weights,
        enable_cp_entropy_loss=False,           # Algorithm 1 (4 terms)
        enable_ilp_loss=False,                  # Algorithm 1 (4 terms)
        cp_tp_distance='l2',                    # notation ||s_CP - s_TP||
    ).to(DEVICE)
    return model


def ablation_forward_kwargs(ablation, task):
    """Forward-pass kwargs (mode, fixed_operator) per ablation."""
    if ablation in ('full', 'no_cp'):
        return {'mode': 'unified', 'fixed_operator': task}
    if ablation == 'no_tp':
        # Bag prediction from CP via baseline_bag MLP (no TP path), but we still
        # pass fixed_operator so constraint_loss CAN be computed against it
        # (weight is zeroed anyway).
        return {'mode': 'baseline_op', 'fixed_operator': task}
    if ablation == 'baseline_op':
        return {'mode': 'baseline_op', 'fixed_operator': None}
    raise ValueError(f'Unknown ablation: {ablation}')


def evaluate(model, loader, ablation, task):
    """Run model on loader, aggregate metrics over the val set."""
    fwd_kw = ablation_forward_kwargs(ablation, task)
    model.eval()
    agg = {'bag_level_accuracy': [], 'instance_level_accuracy': [],
           'constraint_satisfaction_rate': [],
           'bag_minus_constraint': [], 'bag_minus_inst': []}
    with torch.no_grad():
        for images, true_labels, candidate_labels, instance_labels in loader:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            true_labels = true_labels.to(DEVICE)
            preds = model((img1, img2), candidate_labels, **fwd_kw)
            # Constraint computation requires the operator's σ even in
            # baseline_op; pass task so the metric is well-defined.
            mets = comprehensive_evaluation(
                model, preds, true_labels, instance_labels,
                candidate_labels, None, fixed_operator=task,
            )
            for k in agg:
                v = mets.get(k)
                if v is not None:
                    agg[k].append(v)
    return {k: (float(np.mean(v)) if v else None) for k, v in agg.items()}


def train_one(model, train_loader, val_loader, ablation, task, epochs, lr):
    """Train one (ablation, task, seed). Returns final val metrics."""
    fwd_kw = ablation_forward_kwargs(ablation, task)
    opt = optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        for images, true_labels, candidate_labels, _ in train_loader:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            true_labels = true_labels.to(DEVICE)
            preds = model((img1, img2), candidate_labels, **fwd_kw)
            losses = model.compute_unified_loss(
                preds, true_labels, candidate_labels, constraints=None,
                fixed_operator=task,                # enables soft-σ branches
            )
            opt.zero_grad(); losses['total_loss'].backward(); opt.step()
    return evaluate(model, val_loader, ablation, task)


def aggregate(per_seed):
    """Mean ± std across seeds for each metric."""
    out = {}
    for k in per_seed[0]:
        vals = [s[k] for s in per_seed if s[k] is not None]
        if not vals:
            out[k] = {'mean': None, 'std': None}
        else:
            out[k] = {'mean': float(np.mean(vals)),
                      'std':  float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)}
    return out


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    print('=' * 78)
    print('Unified Model Ablations')
    print(f'Tasks: {args.tasks}  Ablations: {args.ablations}')
    print(f'Seeds: {args.num_seeds}  Epochs: {args.epochs}  '
          f'Train: {args.train_n}  Val: {args.val_n}')
    print('=' * 78)

    results = {}  # results[task][ablation] = {agg_metrics, per_seed}

    for task in args.tasks:
        results[task] = {}
        for ablation in args.ablations:
            print(f'\n--- {task} / {ablation} ---')
            seed_results = []
            for seed_idx in range(args.num_seeds):
                set_seed(42 + seed_idx)
                train_loader, val_loader = make_loaders(
                    task, args.train_n, args.val_n, args.batch_size)
                model = build_model_for_ablation(ablation, DATASET_MAX_LABEL[task])
                mets = train_one(model, train_loader, val_loader,
                                 ablation, task, args.epochs, args.lr)
                seed_results.append(mets)
                print(f'  seed {seed_idx+1:>2}/{args.num_seeds}: '
                      f'bag={mets["bag_level_accuracy"]:.3f}  '
                      f'inst={mets["instance_level_accuracy"] or float("nan"):.3f}  '
                      f'cons={mets["constraint_satisfaction_rate"] or float("nan"):.3f}',
                      flush=True)
            results[task][ablation] = {
                'aggregate': aggregate(seed_results),
                'per_seed':  seed_results,
            }

    # --- Save ----------------------------------------------------------------
    out_json = os.path.join(args.save_dir, 'unified_ablations.json')
    with open(out_json, 'w') as f:
        json.dump({'args': vars(args), 'results': results}, f, indent=2)
    print(f'\nWrote {out_json}')

    # --- Pretty print summary table ------------------------------------------
    lines = ['# Unified Model Ablations\n']
    lines.append('| Op | Ablation | BagAcc | InstAcc | Constraint | Bag-Constraint | Bag-Inst |')
    lines.append('|----|----------|-------:|--------:|-----------:|---------------:|---------:|')
    for task in args.tasks:
        for ablation in args.ablations:
            a = results[task][ablation]['aggregate']
            def cell(k):
                m, s = a[k]['mean'], a[k]['std']
                if m is None: return '—'
                return f'{m:.3f}±{s:.3f}'
            lines.append(f'| {task} | {ablation} | {cell("bag_level_accuracy")} | '
                         f'{cell("instance_level_accuracy")} | '
                         f'{cell("constraint_satisfaction_rate")} | '
                         f'{cell("bag_minus_constraint")} | {cell("bag_minus_inst")} |')
    md_path = os.path.join(args.save_dir, 'unified_ablations.md')
    with open(md_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Wrote {md_path}')
    print('\n' + '\n'.join(lines))


if __name__ == '__main__':
    main()
