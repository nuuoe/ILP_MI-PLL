"""
CP inference from OP and fixed TP (Scenario 2).

For each operator, compare strong CP (full Scenario-2 training) against
weak CP (few epochs, small data).

Metrics per σ × {strong, weak}: BagAcc, ConstrSat, InstAcc, F1m.
Aggregate over 20 seeds.

Output: results/figures/cp_inference/{json,md}.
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
    p.add_argument('--cp-conditions', nargs='+', default=['strong', 'weak'])
    # Strong-CP: full training budget. 15 epochs is sufficient when the
    # four-term loss is used (no cp_entropy / no ilp). Earlier
    # versions used 40 epochs to compensate for over-engineered loss weights
    # that, paradoxically, *caused* CP collapse on multiply — see notes in
    # train_scenario2_cp below.
    p.add_argument('--strong-epochs', type=int, default=15)
    p.add_argument('--strong-train-n', type=int, default=2000)
    # Weak-CP: minimal training budget ("weak" condition).
    p.add_argument('--weak-epochs',   type=int, default=2)
    p.add_argument('--weak-train-n',  type=int, default=200)
    p.add_argument('--val-n',         type=int, default=500)
    p.add_argument('--batch-size',    type=int, default=64)
    p.add_argument('--lr',            type=float, default=1e-3)
    p.add_argument('--num-seeds',     type=int, default=20)
    # Scenario-2 training mode. 'unified' (default) is the same path unified_ablations
    # uses for `full`: 3-pass iterative CP↔bag refinement. 'cp_inference' is
    # the single-pass variant; weaker but kept available for ablation.
    p.add_argument('--scenario2-mode', type=str, default='unified',
                   choices=['cp_inference', 'unified'])
    p.add_argument('--save-dir',      type=str,
                   default='results/figures/cp_inference')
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


def train_scenario2_cp(task, train_loader, epochs, lr, scenario2_mode='unified'):
    """Train CP under fixed-σ Scenario 2.

    Loss configuration matches the four-term loss used by
    unified_ablations for the `full` ablation: cp_entropy and ilp losses
    DISABLED, `cp_tp_distance='l2'`, weights = PAPER_WEIGHTS. This is the
    same training procedure that reproduces the unified ablation results and
    — verified on multiply — converges Scenario-2 in 15 epochs to bag~0.97,
    inst~0.98, comfortably matching the multiply/strong Scenario-2 reference
    values (0.914 / 0.949).

    Adding non-zero auxiliary `cp_entropy` and `ilp` weights pulls CP toward
    uniform / toward TP mass on candidates, which interacts poorly with
    multiply's bag-label-0 attractor. The four-term loss alone trains all
    all three operators.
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
    opt = optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        for images, true_labels, candidate_labels, _ in train_loader:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            true_labels = true_labels.to(DEVICE)
            preds = model((img1, img2), candidate_labels,
                          mode=scenario2_mode, fixed_operator=task)
            losses = model.compute_unified_loss(preds, true_labels, candidate_labels,
                                                constraints=None, fixed_operator=task)
            opt.zero_grad(); losses['total_loss'].backward(); opt.step()
    return model


def macro_f1(per_class_tp, per_class_fp, per_class_fn, num_classes=10):
    """Macro-averaged F1 across digit classes 0..9."""
    f1s = []
    for c in range(num_classes):
        tp, fp, fn = per_class_tp[c], per_class_fp[c], per_class_fn[c]
        if tp + fp == 0:
            prec = 0.0
        else:
            prec = tp / (tp + fp)
        if tp + fn == 0:
            rec = 0.0
        else:
            rec = tp / (tp + fn)
        if prec + rec == 0:
            f1 = 0.0
        else:
            f1 = 2 * prec * rec / (prec + rec)
        f1s.append(f1)
    return float(np.mean(f1s))


def evaluate_table3(model, val_loader, task, scenario2_mode='cp_inference'):
    op_fn = OPERATORS[task]
    model.eval()
    bag_correct = bag_total = 0
    constr_satisfied = constr_total = 0
    inst_correct = inst_total = 0
    tp = [0] * 10; fp = [0] * 10; fn = [0] * 10
    with torch.no_grad():
        for images, true_labels, candidate_labels, instance_labels in val_loader:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            preds = model((img1, img2), candidate_labels,
                          mode=scenario2_mode, fixed_operator=task)
            bag_pred = preds['bag_probs'].argmax(dim=1).cpu().numpy()
            d1 = model.cp_classifier(img1).argmax(dim=1).cpu().numpy()
            d2 = model.cp_classifier(img2).argmax(dim=1).cpu().numpy()
            tl = true_labels.numpy()
            for i in range(len(tl)):
                if bag_pred[i] == int(tl[i]):
                    bag_correct += 1
                bag_total += 1
                if op_fn(int(d1[i]), int(d2[i])) == int(tl[i]):
                    constr_satisfied += 1
                constr_total += 1
                t1, t2 = int(instance_labels[i][0]), int(instance_labels[i][1])
                for pred_d, true_d in [(int(d1[i]), t1), (int(d2[i]), t2)]:
                    if pred_d == true_d:
                        inst_correct += 1
                        tp[true_d] += 1
                    else:
                        fp[pred_d] += 1
                        fn[true_d] += 1
                    inst_total += 1
    return {
        'bag_acc':    bag_correct  / max(1, bag_total),
        'constr_sat': constr_satisfied / max(1, constr_total),
        'inst_acc':   inst_correct / max(1, inst_total),
        'f1m':        macro_f1(tp, fp, fn),
    }


def aggregate(per_seed):
    keys = ['bag_acc', 'constr_sat', 'inst_acc', 'f1m']
    return {k: {'mean': float(np.mean([s[k] for s in per_seed])),
                'std':  float(np.std([s[k] for s in per_seed], ddof=1)
                              if len(per_seed) > 1 else 0.0)}
            for k in keys}


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    print('=' * 78)
    print('CP inference (Scenario 2)')
    print(f'Tasks: {args.tasks}  CP conditions: {args.cp_conditions}')
    print(f'Seeds: {args.num_seeds}  strong: {args.strong_epochs}ep x {args.strong_train_n}n  '
          f'weak: {args.weak_epochs}ep x {args.weak_train_n}n')
    print('=' * 78)

    results = {}
    for task in args.tasks:
        results[task] = {}
        for cp_cond in args.cp_conditions:
            epochs = args.strong_epochs if cp_cond == 'strong' else args.weak_epochs
            train_n = args.strong_train_n if cp_cond == 'strong' else args.weak_train_n
            print(f'\n--- {task} / CP={cp_cond} ({epochs}ep x {train_n}n) ---')
            seed_results = []
            for seed_idx in range(args.num_seeds):
                set_seed(42 + seed_idx)
                train_loader, val_loader = make_loaders(
                    task, train_n, args.val_n, args.batch_size)
                model = train_scenario2_cp(task, train_loader, epochs, args.lr,
                                            scenario2_mode=args.scenario2_mode)
                mets = evaluate_table3(model, val_loader, task,
                                       scenario2_mode=args.scenario2_mode)
                seed_results.append(mets)
                print(f'  seed {seed_idx+1:>2}/{args.num_seeds}: '
                      f'bag={mets["bag_acc"]:.3f}  cons={mets["constr_sat"]:.3f}  '
                      f'inst={mets["inst_acc"]:.3f}  f1m={mets["f1m"]:.3f}',
                      flush=True)
            results[task][cp_cond] = {
                'aggregate': aggregate(seed_results),
                'per_seed':  seed_results,
            }

    out_json = os.path.join(args.save_dir, 'cp_inference.json')
    with open(out_json, 'w') as f:
        json.dump({'args': vars(args), 'results': results}, f, indent=2)
    print(f'\nWrote {out_json}')

    lines = ['# CP inference (Scenario 2)\n']
    lines.append('| Op | CP setting | BagAcc | ConstrSat | InstAcc | F1m |')
    lines.append('|----|------------|-------:|----------:|--------:|----:|')
    for task in args.tasks:
        for cp_cond in args.cp_conditions:
            a = results[task][cp_cond]['aggregate']
            cell = lambda k: f'{a[k]["mean"]:.3f}±{a[k]["std"]:.3f}'
            lines.append(f'| {task} | {cp_cond} | {cell("bag_acc")} | '
                         f'{cell("constr_sat")} | {cell("inst_acc")} | {cell("f1m")} |')
    md_path = os.path.join(args.save_dir, 'cp_inference.md')
    with open(md_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Wrote {md_path}')
    print('\n' + '\n'.join(lines))


if __name__ == '__main__':
    main()
