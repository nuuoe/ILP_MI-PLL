"""
Track |E⁺|, |E⁻|, and |E⁺| − |E⁻| per operator during TP discovery.

The ILP objective is max_H(|E⁺| − |E⁻|). The true operator's score
should be highest and rising; wrong operators' scores should fall.

    E⁺ = bags where σ(argmax CP(x₁), argmax CP(x₂)) = true bag label
    E⁻ = bags where σ(argmax CP(x₁), argmax CP(x₂)) ≠ true bag label

Output: results/figures/eplus_eminus_tracking/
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
CONVERGENCE_THRESHOLD = 0.90
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

OPERATORS = {
    'add':      lambda d1, d2: d1 + d2,
    'multiply': lambda d1, d2: d1 * d2,
    'xor':      lambda d1, d2: d1 ^ d2,
}


def set_seed(seed: int):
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
    p.add_argument('--epochs-cp',  type=int, default=10)
    p.add_argument('--epochs-tp',  type=int, default=15)
    p.add_argument('--train-n',    type=int, default=2000)
    p.add_argument('--val-n',      type=int, default=500)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr-cp',      type=float, default=1e-3)
    p.add_argument('--lr-tp',      type=float, default=5e-2)
    p.add_argument('--num-seeds',  type=int, default=3)
    p.add_argument('--save-dir',   type=str,
                   default='results/figures/eplus_eminus_tracking')
    return p.parse_args()


def make_loaders(task, train_n, val_n, batch_size):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_ds = MNISTMIPLLDataset(root='data', train=True,  transition_fn=task,
                                  noise_ratio=0.3, num_candidate_labels=3,
                                  transform=transform)
    val_ds   = MNISTMIPLLDataset(root='data', train=False, transition_fn=task,
                                  noise_ratio=0.3, num_candidate_labels=3,
                                  transform=transform)
    train_loader = DataLoader(Subset(train_ds, range(min(train_n, len(train_ds)))),
                              batch_size=batch_size, shuffle=True,
                              collate_fn=MNISTMIPLLDataset.collate_fn)
    val_loader   = DataLoader(Subset(val_ds, range(min(val_n, len(val_ds)))),
                              batch_size=batch_size, shuffle=False,
                              collate_fn=MNISTMIPLLDataset.collate_fn)
    return train_loader, val_loader


def count_eplus_eminus(model, val_loader):
    """
    For each candidate operator, count E⁺ and E⁻ bags using hard CP predictions.
    E⁺_σ = bags where σ(argmax_d1, argmax_d2) == true_label
    E⁻_σ = bags where σ(argmax_d1, argmax_d2) != true_label
    Returns dict: {'add': {'eplus': N, 'eminus': N, 'score': N}, ...}
    """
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
                    pred = op_fn(int(d1[i]), int(d2[i]))
                    if pred == int(tl[i]):
                        counts[op_name]['eplus'] += 1
                    else:
                        counts[op_name]['eminus'] += 1
    for op in counts:
        counts[op]['score'] = counts[op]['eplus'] - counts[op]['eminus']
    return counts


def measure_digit_accuracy(model, val_loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, _, _, instance_labels in val_loader:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            p1 = model.cp_classifier(img1).argmax(dim=1).cpu()
            p2 = model.cp_classifier(img2).argmax(dim=1).cpu()
            t1 = torch.tensor([d[0] for d in instance_labels], dtype=torch.long)
            t2 = torch.tensor([d[1] for d in instance_labels], dtype=torch.long)
            correct += (p1 == t1).sum().item() + (p2 == t2).sum().item()
            total   += 2 * len(instance_labels)
    return correct / total if total > 0 else 0.0


def run_one(task, args):
    """Single-seed warm condition: train CP then track E+/E- during TP discovery."""
    train_loader, val_loader = make_loaders(task, args.train_n, args.val_n, args.batch_size)

    # Phase 1: Scenario 2 CP-warm with known operator, using the four-term
    # loss (PAPER_WEIGHTS, enable_*=False, cp_tp_distance='l2', mode='unified')
    # consistent with the main experimental drivers.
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
    opt = optim.Adam(model.cp_classifier.parameters(), lr=args.lr_cp)
    for _ in range(args.epochs_cp):
        model.train()
        for images, true_labels, candidate_labels, _ in train_loader:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            true_labels = true_labels.to(DEVICE)
            preds = model((img1, img2), candidate_labels=candidate_labels,
                          mode='unified', fixed_operator=task)
            losses = model.compute_unified_loss(preds, true_labels, candidate_labels,
                                                constraints=None, fixed_operator=task)
            opt.zero_grad(); losses['total_loss'].backward(); opt.step()

    cp_digit_acc = measure_digit_accuracy(model, val_loader)
    epm_after_cp = count_eplus_eminus(model, val_loader)

    # Phase 2: Scenario 1 TP discovery, track E+/E- every epoch.
    # bag-label space must cover every candidate operator's image so the
    # multiply candidate isn't pile-clipped when the active task is add
    # or xor.
    op_max = {'add': 18, 'multiply': 81, 'xor': 15, 'max': 9, 'min': 9}
    candidate_max = max(op_max[o] for o in ('add', 'multiply', 'xor'))
    model2 = UnifiedMIPLLFramework(
        max_label=candidate_max,
        use_learnable_tp=True,
        enable_cp_entropy_loss=False,
        enable_ilp_loss=False,
        cp_tp_distance='l2',
        loss_weights=PAPER_WEIGHTS,
    ).to(DEVICE)
    model2.cp_classifier.load_state_dict(model.cp_classifier.state_dict())
    for p in model2.cp_classifier.parameters():
        p.requires_grad_(False)

    opt2 = optim.Adam([model2.tp.candidate_weights], lr=args.lr_tp)
    convergence_epoch = -1
    history = []

    for epoch in range(args.epochs_tp):
        model2.train()
        for images, true_labels, candidate_labels, _ in train_loader:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            true_labels = true_labels.to(DEVICE)
            preds = model2((img1, img2), candidate_labels=candidate_labels,
                           mode='unified', fixed_operator=None)
            losses = model2.compute_unified_loss(preds, true_labels, candidate_labels,
                                                 constraints=None)
            opt2.zero_grad(); losses['total_loss'].backward(); opt2.step()
            model2.tp.anneal_temperature(factor=0.98, min_temp=0.1)

        w = model2.tp.get_operator_weights()
        epm = count_eplus_eminus(model2, val_loader)

        if convergence_epoch == -1 and w[task] > CONVERGENCE_THRESHOLD:
            convergence_epoch = epoch + 1

        history.append({
            'epoch': epoch + 1,
            'tp_weights': w,
            'eplus_eminus': epm,
            'true_op_score': epm[task]['score'],
            'best_wrong_score': max(
                epm[op]['score'] for op in epm if op != task
            ),
            'score_gap': epm[task]['score'] - max(
                epm[op]['score'] for op in epm if op != task
            ),
        })

    return {
        'cp_digit_acc':      cp_digit_acc,
        'epm_after_cp':      epm_after_cp,
        'convergence_epoch': convergence_epoch,
        'correct':           max(model2.tp.get_operator_weights(),
                                 key=model2.tp.get_operator_weights().get) == task,
        'history':           history,
    }


def mean_val(vals):
    return sum(vals) / len(vals) if vals else 0.0

def std_val(vals):
    if len(vals) < 2: return 0.0
    m = mean_val(vals)
    return (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    print('=' * 70)
    print('Experiment: E⁺/E⁻ Explicit Tracking')
    print('Measuring ILP objective max_H(|E⁺| − |E⁻|) per operator per epoch')
    print(f'Seeds: {args.num_seeds}  CP epochs: {args.epochs_cp}  TP epochs: {args.epochs_tp}')
    print('=' * 70)

    all_results = {}

    for task in args.tasks:
        print(f'\n{"─"*70}')
        print(f'Task: {task.upper()}')
        print(f'{"─"*70}')

        seed_runs = []
        for seed_idx in range(args.num_seeds):
            set_seed(42 + seed_idx)
            print(f'  seed {seed_idx+1}/{args.num_seeds}...', flush=True)
            r = run_one(task, args)
            seed_runs.append(r)

        # Print E+/E- at CP init
        epm0 = seed_runs[0]['epm_after_cp']
        print(f'\n  E⁺/E⁻ after CP training (seed 1, cp_acc={seed_runs[0]["cp_digit_acc"]:.3f}):')
        for op in ['add', 'multiply', 'xor']:
            marker = ' ←' if op == task else ''
            print(f'    {op:>10}: E⁺={epm0[op]["eplus"]:>4}  E⁻={epm0[op]["eminus"]:>4}  '
                  f'score={epm0[op]["score"]:>5}{marker}')

        # Print E+/E- trajectory (seed 1)
        print(f'\n  E⁺−E⁻ score trajectory (seed 1):')
        print(f'  {"Epoch":>5}  {"true_op score":>14}  {"best_wrong score":>16}  '
              f'{"gap":>6}  {"true_w":>8}')
        for h in seed_runs[0]['history']:
            tw = h['tp_weights'][task]
            print(f'  {h["epoch"]:>5}  {h["true_op_score"]:>14.0f}  '
                  f'{h["best_wrong_score"]:>16.0f}  {h["score_gap"]:>6.0f}  {tw:>8.3f}')

        # Summary stats
        conv_eps = [r['convergence_epoch'] for r in seed_runs]
        valid    = [e for e in conv_eps if e != -1]
        corrects = [r['correct'] for r in seed_runs]

        print(f'\n  correct_rate={sum(corrects)/args.num_seeds:.0%}  '
              f'conv_ep={mean_val(valid):.1f}±{std_val(valid):.1f}  '
              f'conv_rate={len(valid)/args.num_seeds:.0%}')

        all_results[task] = {
            'per_seed':       seed_runs,
            'correct_rate':   sum(corrects) / args.num_seeds,
            'convergence_rate': len(valid) / args.num_seeds,
            'convergence_epoch_mean': mean_val(valid) if valid else -1,
        }

    save_path = os.path.join(args.save_dir, 'eplus_eminus_tracking.json')
    with open(save_path, 'w') as f:
        json.dump({'args': vars(args), 'results': all_results}, f, indent=2)
    print(f'\nSaved → {save_path}')


if __name__ == '__main__':
    main()
