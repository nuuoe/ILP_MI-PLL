"""
Background-knowledge size scan: vary |B| from 1 to 5 and measure TP
discovery convergence.

For each σ_true ∈ {add, multiply, xor}, candidate sets B range from
{σ_true} up to {add, multiply, xor, max, min}.

Metrics per (task, |B|, seed): convergence_epoch, op_selected, op_correct,
final_weight_true, margin.

Output: results/figures/background_knowledge_size/{json,md}.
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
from mipll_unified_framework import UnifiedMIPLLFramework

DATASET_MAX_LABEL = {'add': 18, 'multiply': 81, 'xor': 15}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CONVERGENCE_THRESHOLD = 0.90


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def b_sets_for_task(task):
    """Candidate sets to evaluate; σ_true must be in each."""
    others = [o for o in ['add', 'multiply', 'xor'] if o != task]
    return [
        ('size1_true_only',     [task]),
        ('size2_true+1',        [task, others[0]]),
        ('size3_default_ops',   ['add', 'multiply', 'xor']),
        ('size4_add_max',       ['add', 'multiply', 'xor', 'max']),
        ('size5_add_max_min',   ['add', 'multiply', 'xor', 'max', 'min']),
    ]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--tasks',         nargs='+', default=['add', 'multiply', 'xor'])
    p.add_argument('--epochs-cp',     type=int, default=8)
    p.add_argument('--epochs-tp',     type=int, default=20)
    p.add_argument('--train-n',       type=int, default=2000)
    p.add_argument('--val-n',         type=int, default=500)
    p.add_argument('--batch-size',    type=int, default=64)
    p.add_argument('--lr-cp',         type=float, default=1e-3)
    p.add_argument('--lr-tp',         type=float, default=5e-2)
    p.add_argument('--num-seeds',     type=int, default=10)
    p.add_argument('--seed-offset',   type=int, default=0,
                   help='Added to base 42 for the first seed; lets us split '
                        'a run across parallel cluster jobs by giving each '
                        'job a disjoint seed slice.')
    p.add_argument('--save-dir',      type=str,
                   default='results/figures/background_knowledge_size')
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


PAPER_WEIGHTS = {'constraint': 1.0, 'cp_tp': 0.5,
                 'cp_confidence': 0.05, 'cp_entropy': 0.0, 'ilp': 0.0}


def train_cp(task, train_loader, epochs, lr):
    """Phase 1: Scenario 2 CP-warm under fixed sigma.

    Uses the four-term loss with PAPER_WEIGHTS, enable_cp_entropy_loss=False,
    enable_ilp_loss=False, cp_tp_distance='l2', mode='unified', matching the
    convention used in tp_inference / cp_inference / op_noise_sensitivity.
    Non-zero auxiliary entropy/ILP weights destabilise CP training on the
    `multiply` operator (multiplicative zero-attractor) at multi-seed scale.
    """
    model = UnifiedMIPLLFramework(
        max_label=DATASET_MAX_LABEL[task],
        use_learnable_tp=False,
        enable_cp_entropy_loss=False,
        enable_ilp_loss=False,
        cp_tp_distance='l2',
        loss_weights=PAPER_WEIGHTS,
    ).to(DEVICE)
    opt = optim.Adam(model.cp_classifier.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        for images, true_labels, candidate_labels, _ in train_loader:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            true_labels = true_labels.to(DEVICE)
            preds = model((img1, img2), candidate_labels,
                          mode='unified', fixed_operator=task)
            losses = model.compute_unified_loss(preds, true_labels, candidate_labels,
                                                constraints=None, fixed_operator=task)
            opt.zero_grad(); losses['total_loss'].backward(); opt.step()
    return model


def discover_tp_with_B(task, cp_model, B_ops, train_loader, epochs, lr):
    """Phase 2: train candidate_weights for the supplied candidate set B
    under the four-term loss."""
    # Bag-label range needs to cover all operators' outputs. Use max over B.
    # For mixed (e.g. add+multiply), use multiply's range (81).
    op_max = {
        'add': 18, 'multiply': 81, 'xor': 15, 'max': 9, 'min': 9,
    }
    max_label = max(op_max[o] for o in B_ops)

    model = UnifiedMIPLLFramework(
        max_label=max_label,
        use_learnable_tp=True,
        candidate_operators=B_ops,
        enable_cp_entropy_loss=False,
        enable_ilp_loss=False,
        cp_tp_distance='l2',
        loss_weights=PAPER_WEIGHTS,
    ).to(DEVICE)
    model.cp_classifier.load_state_dict(cp_model.cp_classifier.state_dict())
    for p in model.cp_classifier.parameters():
        p.requires_grad_(False)

    opt = optim.Adam([model.tp.candidate_weights], lr=lr)
    history = []
    convergence_epoch = -1

    for epoch in range(epochs):
        model.train()
        for images, true_labels, candidate_labels, _ in train_loader:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            true_labels = true_labels.to(DEVICE)
            preds = model((img1, img2), candidate_labels, mode='unified',
                          fixed_operator=None)
            losses = model.compute_unified_loss(preds, true_labels, candidate_labels,
                                                constraints=None)
            opt.zero_grad(); losses['total_loss'].backward(); opt.step()
            model.tp.anneal_temperature(factor=0.98, min_temp=0.1)
        w = model.tp.get_operator_weights()
        history.append({'epoch': epoch + 1, 'weights': w,
                        'argmax': max(w, key=w.get)})
        if convergence_epoch == -1 and w.get(task, 0.0) > CONVERGENCE_THRESHOLD:
            convergence_epoch = epoch + 1
    final_w = model.tp.get_operator_weights()
    return final_w, convergence_epoch, history


def run_one(task, B_name, B_ops, args, seed):
    set_seed(seed)
    train_loader, val_loader = make_loaders(
        task, args.train_n, args.val_n, args.batch_size)
    cp_model = train_cp(task, train_loader, args.epochs_cp, args.lr_cp)
    final_w, conv_ep, history = discover_tp_with_B(
        task, cp_model, B_ops, train_loader, args.epochs_tp, args.lr_tp)
    op_argmax = max(final_w, key=final_w.get)
    w_true = final_w.get(task, 0.0)
    others = [v for k, v in final_w.items() if k != task]
    margin = w_true - (max(others) if others else 0.0)
    return {
        'task':              task,
        'B_name':            B_name,
        'B_ops':             B_ops,
        'B_size':            len(B_ops),
        'convergence_epoch': conv_ep,
        'op_selected':       op_argmax,
        'op_correct':        int(op_argmax == task),
        'w_true':            w_true,
        'margin':            margin,
        'final_weights':     final_w,
    }


def aggregate(per_seed):
    """Aggregate per-seed metrics; drop NaN seeds (collapsed CP can produce
    NaN candidate_weights after Gumbel/softmax under extreme gradient blow-up)."""
    valid_conv = [s['convergence_epoch'] for s in per_seed if s['convergence_epoch'] != -1]
    w_true_vals = [s['w_true']  for s in per_seed if not np.isnan(s['w_true'])]
    margin_vals = [s['margin']  for s in per_seed if not np.isnan(s['margin'])]
    n_nan = len(per_seed) - len(w_true_vals)
    return {
        'op_sel_acc':   float(np.mean([s['op_correct'] for s in per_seed])),
        'convergence_rate': len(valid_conv) / len(per_seed) if per_seed else 0.0,
        'convergence_epoch_mean': float(np.mean(valid_conv)) if valid_conv else None,
        'convergence_epoch_std':  float(np.std(valid_conv, ddof=1)) if len(valid_conv) > 1 else 0.0,
        'w_true_mean': float(np.mean(w_true_vals)) if w_true_vals else None,
        'w_true_std':  float(np.std(w_true_vals, ddof=1)) if len(w_true_vals) > 1 else 0.0,
        'margin_mean': float(np.mean(margin_vals)) if margin_vals else None,
        'margin_std':  float(np.std(margin_vals, ddof=1)) if len(margin_vals) > 1 else 0.0,
        'nan_seeds':   int(n_nan),
    }


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    print('=' * 78)
    print('Background-knowledge scan — does |B| affect TP discovery?')
    print(f'Tasks: {args.tasks}  Seeds: {args.num_seeds}  '
          f'CP-epochs: {args.epochs_cp}  TP-epochs: {args.epochs_tp}')
    print('=' * 78)

    results = {}
    for task in args.tasks:
        results[task] = {}
        for B_name, B_ops in b_sets_for_task(task):
            print(f'\n--- {task} / {B_name} = {B_ops} ---')
            seed_results = []
            for seed_idx in range(args.num_seeds):
                r = run_one(task, B_name, B_ops, args,
                            seed=42 + args.seed_offset + seed_idx)
                seed_results.append(r)
                ce = r['convergence_epoch']
                print(f'  seed {seed_idx+1:>2}/{args.num_seeds}: '
                      f'op={r["op_selected"]}({r["op_correct"]})  '
                      f'w_true={r["w_true"]:.3f}  margin={r["margin"]:.3f}  '
                      f'conv_ep={ce if ce != -1 else "never"}',
                      flush=True)
            results[task][B_name] = {
                'B_ops':     B_ops,
                'aggregate': aggregate(seed_results),
                'per_seed':  seed_results,
            }

    out_json = os.path.join(args.save_dir, 'background_knowledge_size.json')
    with open(out_json, 'w') as f:
        json.dump({'args': vars(args), 'results': results}, f, indent=2)
    print(f'\nWrote {out_json}')

    lines = ['# Background-knowledge scan — |B| vs TP discovery\n']
    lines.append('| Op | B | |B| | OpSelAcc | ConvRate | ConvEp | w_true | Margin |')
    lines.append('|----|---|----:|---------:|---------:|-------:|-------:|-------:|')
    for task in args.tasks:
        for B_name, B_ops in b_sets_for_task(task):
            a = results[task][B_name]['aggregate']
            ce = (f'{a["convergence_epoch_mean"]:.1f}±{a["convergence_epoch_std"]:.1f}'
                  if a["convergence_epoch_mean"] is not None else '—')
            lines.append(f'| {task} | {",".join(B_ops)} | {len(B_ops)} | '
                         f'{a["op_sel_acc"]:.2f} | {a["convergence_rate"]:.2f} | {ce} | '
                         f'{a["w_true_mean"]:.3f}±{a["w_true_std"]:.3f} | '
                         f'{a["margin_mean"]:.3f}±{a["margin_std"]:.3f} |')
    md_path = os.path.join(args.save_dir, 'background_knowledge_size.md')
    with open(md_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Wrote {md_path}')
    print('\n' + '\n'.join(lines))


if __name__ == '__main__':
    main()
