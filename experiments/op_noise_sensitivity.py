"""
TP inference under OP corruption (noise study).

For each operator × noise level ∈ {0.0, 0.1, ..., 0.9}: corrupt OP labels
with probability `op_noise_ratio`, train CP and TP under noised OP, and
evaluate on a clean validation set.

Metrics: ConsRatio, RatioMargin. Aggregate over 10 seeds.

Output: results/figures/op_noise_sensitivity/{json,md}.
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
    p.add_argument('--noise-levels',  nargs='+', type=float,
                   default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    p.add_argument('--epochs-cp',     type=int, default=8)
    p.add_argument('--epochs-tp',     type=int, default=15)
    p.add_argument('--train-n',       type=int, default=2000)
    p.add_argument('--val-n',         type=int, default=500)
    p.add_argument('--batch-size',    type=int, default=64)
    p.add_argument('--lr-cp',         type=float, default=1e-3)
    p.add_argument('--lr-tp',         type=float, default=5e-2)
    p.add_argument('--num-seeds',     type=int, default=10)
    p.add_argument('--save-dir',      type=str,
                   default='results/figures/op_noise_sensitivity')
    return p.parse_args()


def make_loaders(task, train_n, val_n, batch_size, op_noise):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_ds = MNISTMIPLLDataset(root='data', train=True, transition_fn=task,
                                 noise_ratio=0.3, num_candidate_labels=3,
                                 op_noise_ratio=op_noise,
                                 transform=transform)
    val_ds   = MNISTMIPLLDataset(root='data', train=False, transition_fn=task,
                                 noise_ratio=0.3, num_candidate_labels=3,
                                 op_noise_ratio=0.0,             # CLEAN val OP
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


def train_cp(task, train_loader, epochs, lr):
    """Stage-1 CP training under fixed σ with OP-noise corrupted bags.

    Loss configuration matches Algorithm 1's four-term loss
    (`enable_cp_entropy_loss=False`, `enable_ilp_loss=False`,
    `cp_tp_distance='l2'`) and uses `mode='unified'`. The earlier
    configuration (`mode='cp_inference'` + `enable_cp_entropy_loss=True`
    + `enable_ilp_loss=True`) collapsed the `multiply` operator to the
    bag-label-0 attractor at every noise level; see the parallel fix in
    `cp_inference.train_scenario2_cp`.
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
        for images, observed_labels, candidate_labels, _ in train_loader:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            observed_labels = observed_labels.to(DEVICE)
            preds = model((img1, img2), candidate_labels,
                          mode='unified', fixed_operator=task)
            losses = model.compute_unified_loss(
                preds, observed_labels, candidate_labels,
                constraints=None, fixed_operator=task)
            opt.zero_grad(); losses['total_loss'].backward(); opt.step()
    return model


def discover_tp(task, cp_model, train_loader, epochs, lr):
    """TP-discovery phase with the four-term loss
    (`enable_cp_entropy_loss=False`, `enable_ilp_loss=False`,
    `cp_tp_distance='l2'`, weights = `PAPER_WEIGHTS`). The earlier
    configuration used framework defaults plus heavy weighting on the
    E+/E- regulariser, which drove `multiply` to chance at every noise
    level — see the parallel fix in `tp_inference.discover_tp`.
    """
    PAPER_WEIGHTS = {'constraint': 1.0, 'cp_tp': 0.5,
                     'cp_confidence': 0.05, 'cp_entropy': 0.0, 'ilp': 0.0}
    # bag-label space must cover every candidate operator's image so the
    # multiply candidate isn't pile-clipped into the top bin when the
    # active task is add or xor.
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
        for images, observed_labels, candidate_labels, _ in train_loader:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            observed_labels = observed_labels.to(DEVICE)
            preds = model((img1, img2), candidate_labels, mode='unified',
                          fixed_operator=None)
            losses = model.compute_unified_loss(preds, observed_labels,
                                                candidate_labels, constraints=None)
            opt.zero_grad(); losses['total_loss'].backward(); opt.step()
            model.tp.anneal_temperature(factor=0.98, min_temp=0.1)
    return model


def count_eplus_eminus_per_op(model, val_loader):
    model.eval()
    counts = {op: {'eplus': 0, 'eminus': 0} for op in OPERATORS}
    with torch.no_grad():
        # Val set is clean (op_noise=0), so observed_labels = true bag labels.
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


def run_one(task, noise, args, seed):
    set_seed(seed)
    train_loader, val_loader = make_loaders(
        task, args.train_n, args.val_n, args.batch_size, op_noise=noise)
    cp_model = train_cp(task, train_loader, args.epochs_cp, args.lr_cp)
    tp_model = discover_tp(task, cp_model, train_loader,
                           args.epochs_tp, args.lr_tp)
    counts = count_eplus_eminus_per_op(tp_model, val_loader)
    ratios = {op: counts[op]['eplus'] / max(1, counts[op]['eplus'] + counts[op]['eminus'])
              for op in counts}
    true_ratio = ratios[task]
    best_other = max(r for op, r in ratios.items() if op != task)
    return {
        'cons_ratio':   true_ratio,
        'ratio_margin': true_ratio - best_other,
        'eplus_eminus': counts,
        'op_weights':   tp_model.tp.get_operator_weights(),
    }


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    print('=' * 78)
    print('OP Quality Sensitivity (noise study)')
    print(f'Tasks: {args.tasks}  Noise levels: {args.noise_levels}')
    print(f'Seeds: {args.num_seeds}')
    print('=' * 78)

    results = {}
    for task in args.tasks:
        results[task] = {}
        for noise in args.noise_levels:
            print(f'\n--- {task} / noise={noise:.1f} ---')
            seed_results = []
            for seed_idx in range(args.num_seeds):
                mets = run_one(task, noise, args, seed=42 + seed_idx)
                seed_results.append(mets)
                print(f'  seed {seed_idx+1:>2}/{args.num_seeds}: '
                      f'cons_ratio={mets["cons_ratio"]:.3f}  '
                      f'margin={mets["ratio_margin"]:.3f}',
                      flush=True)
            cr = [s['cons_ratio'] for s in seed_results]
            rm = [s['ratio_margin'] for s in seed_results]
            results[task][f'{noise:.1f}'] = {
                'aggregate': {
                    'cons_ratio': {'mean': float(np.mean(cr)),
                                   'std': float(np.std(cr, ddof=1)
                                                if len(cr) > 1 else 0.0)},
                    'ratio_margin': {'mean': float(np.mean(rm)),
                                     'std': float(np.std(rm, ddof=1)
                                                  if len(rm) > 1 else 0.0)},
                },
                'per_seed': seed_results,
            }

    out_json = os.path.join(args.save_dir, 'op_noise_sensitivity.json')
    with open(out_json, 'w') as f:
        json.dump({'args': vars(args), 'results': results}, f, indent=2)
    print(f'\nWrote {out_json}')

    lines = ['# OP Noise Sensitivity\n']
    lines.append('| Op | Noise | ConsRatio | RatioMargin |')
    lines.append('|----|------:|----------:|------------:|')
    for task in args.tasks:
        for noise in args.noise_levels:
            a = results[task][f'{noise:.1f}']['aggregate']
            cell = lambda k: f'{a[k]["mean"]:.3f}±{a[k]["std"]:.3f}'
            lines.append(f'| {task} | {noise:.1f} | {cell("cons_ratio")} | '
                         f'{cell("ratio_margin")} |')
    md_path = os.path.join(args.save_dir, 'op_noise_sensitivity.md')
    with open(md_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Wrote {md_path}')
    print('\n' + '\n'.join(lines[:15]) + '\n...')


if __name__ == '__main__':
    main()
