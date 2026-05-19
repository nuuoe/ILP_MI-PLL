"""
TP inference from OP and CP (Scenario 1).

For each operator, train LearnableTP's candidate_weights given a fixed
CP. Compare strong CP (pre-trained via Scenario 2) against random CP.

Metrics per σ × {strong, random}: OpSelAcc, ConsRatio, ConsScore, RatioMargin.
Aggregate over 20 seeds.

Output: results/figures/tp_inference/{json,md}.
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
import torch.nn.functional as F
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

OPERATORS = {
    'add':      lambda a, b: a + b,
    'multiply': lambda a, b: a * b,
    'xor':      lambda a, b: a ^ b,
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
    p.add_argument('--tasks',         nargs='+', default=['add', 'multiply', 'xor'])
    p.add_argument('--cp-conditions', nargs='+', default=['strong', 'random'])
    p.add_argument('--epochs-cp',     type=int, default=10)
    p.add_argument('--epochs-tp',     type=int, default=15)
    p.add_argument('--train-n',       type=int, default=2000)
    p.add_argument('--val-n',         type=int, default=500)
    p.add_argument('--batch-size',    type=int, default=64)
    p.add_argument('--lr-cp',         type=float, default=1e-3)
    p.add_argument('--lr-tp',         type=float, default=5e-2)
    p.add_argument('--num-seeds',     type=int, default=20)
    p.add_argument('--save-dir',      type=str,
                   default='results/figures/tp_inference')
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


def train_cp_warm(task, train_loader, val_loader, epochs, lr):
    """Phase 1: Scenario 2 — pre-train CP with known σ. Returns trained model.

    Uses the four-term loss with `enable_cp_entropy_loss=False`,
    `enable_ilp_loss=False`, `cp_tp_distance='l2'`, `mode='unified'`, and
    `PAPER_WEIGHTS`. Auxiliary entropy and ILP-style regularisers are kept
    disabled because adding them with non-zero weight destabilises Scenario-2
    training on `multiply` (non-1-unambiguous, multiplicative zero-attractor).
    XOR's Scenario-2 collapse is structural — driven by 1-unambiguity failure
    on `c=10` — and is not addressed by extra regularisation here.
    """
    PAPER_WEIGHTS = {'constraint': 1.0, 'cp_tp': 0.5,
                     'cp_confidence': 0.05, 'cp_entropy': 0.0, 'ilp': 0.0}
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


def fresh_cp_random(task):
    """Random-CP condition: fresh untrained framework."""
    return UnifiedMIPLLFramework(
        max_label=DATASET_MAX_LABEL[task],
        use_learnable_tp=False,
    ).to(DEVICE)


def discover_tp(task, cp_model, train_loader, epochs, lr):
    """Phase 2: Scenario 1 — train candidate_weights only, freeze CP.

    Uses the four-term loss with `enable_cp_entropy_loss=False`,
    `enable_ilp_loss=False`, `cp_tp_distance='l2'`, and `PAPER_WEIGHTS`
    matching `train_cp_warm`. A heavy `ilp` regulariser on the E+/E- score
    interacts with the multiplicative zero-attractor and pulls
    `candidate_weights` away from `multiply` — `PAPER_WEIGHTS` keeps that
    weight at zero.
    """
    PAPER_WEIGHTS = {'constraint': 1.0, 'cp_tp': 0.5,
                     'cp_confidence': 0.05, 'cp_entropy': 0.0, 'ilp': 0.0}
    # bag-label space must cover every candidate operator's image (the
    # LearnableTP candidate list defaults to {add, multiply, xor}, so
    # bag_probs needs at least 82 columns to host multiply's range
    # without clipping). Using DATASET_MAX_LABEL[task] here pile-clipped
    # multiply's mass into the top bin for add/xor tasks.
    op_max = {'add': 18, 'multiply': 81, 'xor': 15, 'max': 9, 'min': 9}
    candidate_max = max(op_max[o] for o in ('add', 'multiply', 'xor'))
    model = UnifiedMIPLLFramework(
        max_label=candidate_max,
        use_learnable_tp=True,
        enable_cp_entropy_loss=False,
        enable_ilp_loss=False,
        cp_tp_distance='l2',
        loss_weights=PAPER_WEIGHTS,
    ).to(DEVICE)
    model.cp_classifier.load_state_dict(cp_model.cp_classifier.state_dict())
    for p in model.cp_classifier.parameters():
        p.requires_grad_(False)
    opt = optim.Adam([model.tp.candidate_weights], lr=lr)
    for _ in range(epochs):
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
    return model


def count_eplus_eminus_per_op(model, val_loader):
    """Hard E^+ / E^- counts for each candidate operator using argmax CP."""
    model.eval()
    counts = {op: {'eplus': 0, 'eminus': 0} for op in OPERATORS}
    with torch.no_grad():
        for images, true_labels, _, _ in val_loader:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            d1 = model.cp_classifier(img1).argmax(dim=1).cpu().numpy()
            d2 = model.cp_classifier(img2).argmax(dim=1).cpu().numpy()
            tl = true_labels.numpy()
            for op_name, op_fn in OPERATORS.items():
                for i in range(len(tl)):
                    if op_fn(int(d1[i]), int(d2[i])) == int(tl[i]):
                        counts[op_name]['eplus'] += 1
                    else:
                        counts[op_name]['eminus'] += 1
    return counts


def compute_table2_metrics(model, val_loader, true_task):
    """ConsRatio / ConsScore / RatioMargin for one trained model."""
    counts = count_eplus_eminus_per_op(model, val_loader)
    ratios = {op: counts[op]['eplus'] / max(1, counts[op]['eplus'] + counts[op]['eminus'])
              for op in counts}
    scores = {op: counts[op]['eplus'] - counts[op]['eminus'] for op in counts}
    true_ratio = ratios[true_task]
    best_other = max(r for op, r in ratios.items() if op != true_task)
    learned_w = model.tp.get_operator_weights()
    op_argmax = max(learned_w, key=learned_w.get)
    return {
        'cons_ratio':    true_ratio,
        'cons_score':    scores[true_task],
        'ratio_margin':  true_ratio - best_other,
        'op_selected':   op_argmax,
        'op_correct':    int(op_argmax == true_task),
        'op_weights':    learned_w,
        'eplus_eminus':  counts,
    }


def aggregate(per_seed):
    """Mean ± std across seeds for the scalar Table-2 metrics."""
    keys = ['cons_ratio', 'cons_score', 'ratio_margin']
    out = {}
    for k in keys:
        vals = [s[k] for s in per_seed]
        out[k] = {'mean': float(np.mean(vals)),
                  'std':  float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)}
    op_sel = [s['op_correct'] for s in per_seed]
    out['op_sel_acc'] = {'mean': float(np.mean(op_sel)),
                         'std':  float(np.std(op_sel, ddof=1) if len(op_sel) > 1 else 0.0)}
    return out


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    print('=' * 78)
    print('TP inference from OP and CP (Scenario 1)')
    print(f'Tasks: {args.tasks}  CP conditions: {args.cp_conditions}')
    print(f'Seeds: {args.num_seeds}  CP-epochs: {args.epochs_cp}  TP-epochs: {args.epochs_tp}')
    print('=' * 78)

    results = {}
    for task in args.tasks:
        results[task] = {}
        for cp_cond in args.cp_conditions:
            print(f'\n--- {task} / CP={cp_cond} ---')
            seed_results = []
            for seed_idx in range(args.num_seeds):
                set_seed(42 + seed_idx)
                train_loader, val_loader = make_loaders(
                    task, args.train_n, args.val_n, args.batch_size)
                if cp_cond == 'strong':
                    cp_model = train_cp_warm(task, train_loader, val_loader,
                                             args.epochs_cp, args.lr_cp)
                else:
                    cp_model = fresh_cp_random(task)
                tp_model = discover_tp(task, cp_model, train_loader,
                                       args.epochs_tp, args.lr_tp)
                mets = compute_table2_metrics(tp_model, val_loader, task)
                seed_results.append(mets)
                print(f'  seed {seed_idx+1:>2}/{args.num_seeds}: '
                      f'op={mets["op_selected"]}({mets["op_correct"]})  '
                      f'cons_ratio={mets["cons_ratio"]:.3f}  '
                      f'cons_score={mets["cons_score"]}  '
                      f'margin={mets["ratio_margin"]:.3f}',
                      flush=True)
            results[task][cp_cond] = {
                'aggregate': aggregate(seed_results),
                'per_seed':  seed_results,
            }

    out_json = os.path.join(args.save_dir, 'tp_inference.json')
    with open(out_json, 'w') as f:
        json.dump({'args': vars(args), 'results': results}, f, indent=2)
    print(f'\nWrote {out_json}')

    lines = ['# TP inference (Scenario 1)\n']
    lines.append('| Op | CP setting | OpSelAcc | ConsRatio | ConsScore | RatioMargin |')
    lines.append('|----|------------|---------:|----------:|----------:|------------:|')
    for task in args.tasks:
        for cp_cond in args.cp_conditions:
            a = results[task][cp_cond]['aggregate']
            def cell(k, fmt='.3f'):
                return f'{a[k]["mean"]:{fmt}}±{a[k]["std"]:{fmt}}'
            lines.append(f'| {task} | {cp_cond} | {cell("op_sel_acc")} | '
                         f'{cell("cons_ratio")} | {cell("cons_score", ".2f")} | '
                         f'{cell("ratio_margin")} |')
    md_path = os.path.join(args.save_dir, 'tp_inference.md')
    with open(md_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Wrote {md_path}')
    print('\n' + '\n'.join(lines))


if __name__ == '__main__':
    main()
