"""
Data efficiency: how many bags are needed for reliable TP discovery?

Theory prediction: add < multiply < xor (complexity ordering on data).
A run counts as successful if both correct_rate > 50% and
convergence_rate > 50% across seeds.

Output: results/figures/data_efficiency/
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

DATASET_MAX_LABEL     = {'add': 18, 'multiply': 81, 'xor': 15}
CONVERGENCE_THRESHOLD = 0.90
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TRAIN_SIZES = [50, 100, 250, 500, 1000, 2000, 3000, 5000]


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
    p.add_argument('--tasks',        nargs='+', default=['add', 'multiply', 'xor'])
    p.add_argument('--train-sizes',  nargs='+', type=int, default=TRAIN_SIZES)
    p.add_argument('--val-n',        type=int, default=500)
    p.add_argument('--epochs-cp',    type=int, default=10)
    p.add_argument('--epochs-tp',    type=int, default=10)
    p.add_argument('--batch-size',   type=int, default=64)
    p.add_argument('--lr-cp',        type=float, default=1e-3)
    p.add_argument('--lr-tp',        type=float, default=5e-2)
    p.add_argument('--num-seeds',    type=int, default=3)
    p.add_argument('--save-dir',     type=str,
                   default='results/figures/data_efficiency')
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
    n_train = min(train_n, len(train_ds))
    train_loader = DataLoader(Subset(train_ds, range(n_train)),
                              batch_size=min(batch_size, n_train), shuffle=True,
                              collate_fn=MNISTMIPLLDataset.collate_fn)
    val_loader   = DataLoader(Subset(val_ds, range(min(val_n, len(val_ds)))),
                              batch_size=batch_size, shuffle=False,
                              collate_fn=MNISTMIPLLDataset.collate_fn)
    return train_loader, val_loader


def measure_digit_accuracy(model, val_loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, _, _, instance_labels in val_loader:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            p1 = model.cp_classifier(img1).argmax(dim=1).cpu()
            p2 = model.cp_classifier(img2).argmax(dim=1).cpu()
            t1 = torch.tensor([d[0] for d in instance_labels])
            t2 = torch.tensor([d[1] for d in instance_labels])
            correct += (p1 == t1).sum().item() + (p2 == t2).sum().item()
            total   += 2 * len(instance_labels)
    return correct / total if total > 0 else 0.0


def measure_eplus_ratio(model, val_loader):
    model.eval()
    eplus = total = 0
    with torch.no_grad():
        for images, _, candidate_labels, _ in val_loader:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            preds = model((img1, img2), candidate_labels=candidate_labels,
                          mode='tp_inference')
            for i, cands in enumerate(candidate_labels):
                if preds['bag_probs'][i].argmax().item() in cands:
                    eplus += 1
                total += 1
    return eplus / total if total > 0 else 0.0


def run_one(task, train_n, args):
    """Single-seed warm condition (Scenario 2 → Scenario 1)."""
    train_loader, val_loader = make_loaders(task, train_n, args.val_n, args.batch_size)

    # Phase 1 — Scenario 2: train CP
    model = UnifiedMIPLLFramework(
        max_label=DATASET_MAX_LABEL[task],
        use_learnable_tp=False,
        loss_weights={'constraint': 1.0, 'cp_tp': 0.5,
                      'cp_confidence': 0.1, 'cp_entropy': 0.15, 'ilp': 0.5}
    ).to(DEVICE)
    opt = optim.Adam(model.cp_classifier.parameters(), lr=args.lr_cp)
    for _ in range(args.epochs_cp):
        model.train()
        for images, true_labels, candidate_labels, _ in train_loader:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            true_labels = true_labels.to(DEVICE)
            preds = model((img1, img2), candidate_labels=candidate_labels,
                          mode='cp_inference', fixed_operator=task)
            losses = model.compute_unified_loss(preds, true_labels, candidate_labels,
                                                constraints=None, fixed_operator=task)
            opt.zero_grad(); losses['total_loss'].backward(); opt.step()

    cp_digit_acc = measure_digit_accuracy(model, val_loader)

    # Phase 2 — Scenario 1: discover TP
    model2 = UnifiedMIPLLFramework(
        max_label=DATASET_MAX_LABEL[task],
        use_learnable_tp=True,
        loss_weights={'constraint': 0.3, 'cp_tp': 0.1,
                      'cp_confidence': 0.01, 'cp_entropy': 0.05, 'ilp': 3.0}
    ).to(DEVICE)
    model2.cp_classifier.load_state_dict(model.cp_classifier.state_dict())
    for p in model2.cp_classifier.parameters():
        p.requires_grad_(False)

    opt2 = optim.Adam([model2.tp.candidate_weights], lr=args.lr_tp)
    convergence_epoch = -1
    for epoch in range(args.epochs_tp):
        model2.train()
        for images, true_labels, candidate_labels, _ in train_loader:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            true_labels = true_labels.to(DEVICE)
            preds = model2((img1, img2), candidate_labels=candidate_labels,
                           mode='tp_inference')
            losses = model2.compute_unified_loss(preds, true_labels, candidate_labels,
                                                 constraints=None)
            opt2.zero_grad(); losses['total_loss'].backward(); opt2.step()
            model2.tp.anneal_temperature(factor=0.98, min_temp=0.1)

        w = model2.tp.get_operator_weights()
        if convergence_epoch == -1 and w[task] > CONVERGENCE_THRESHOLD:
            convergence_epoch = epoch + 1

    final_w    = model2.tp.get_operator_weights()
    eplus      = measure_eplus_ratio(model2, val_loader)
    discovered = max(final_w, key=final_w.get)
    return {
        'train_n':           train_n,
        'cp_digit_acc':      cp_digit_acc,
        'discovered_op':     discovered,
        'correct':           discovered == task,
        'converged':         convergence_epoch != -1,   # weight exceeded threshold
        'convergence_epoch': convergence_epoch,
        'final_weights':     final_w,
        'eplus_ratio':       eplus,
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
    print('Experiment: Data Efficiency')
    print(f'Seeds: {args.num_seeds}  CP epochs: {args.epochs_cp}  TP epochs: {args.epochs_tp}')
    print('Minimum bags metric: correct_rate > 50% AND convergence_rate > 50%')
    print('=' * 70)

    all_results = {}

    for task in args.tasks:
        print(f'\n{"─"*70}')
        print(f'Task: {task.upper()}')
        print(f'{"─"*70}')
        task_results = []

        for train_n in args.train_sizes:
            seed_runs = []
            for seed_idx in range(args.num_seeds):
                set_seed(42 + seed_idx)
                r = run_one(task, train_n, args)
                seed_runs.append(r)

            cp_accs  = [r['cp_digit_acc']     for r in seed_runs]
            corrects = [r['correct']           for r in seed_runs]
            converged = [r['converged']        for r in seed_runs]
            conv_eps = [r['convergence_epoch'] for r in seed_runs]
            eplus    = [r['eplus_ratio']       for r in seed_runs]
            valid    = [e for e in conv_eps if e != -1]

            # Bimodality detection for XOR
            bimodal = (any(a < 0.10 for a in cp_accs) and any(a > 0.90 for a in cp_accs))

            agg = {
                'train_n':               train_n,
                'cp_digit_acc_mean':     mean_val(cp_accs),
                'cp_digit_acc_std':      std_val(cp_accs),
                'cp_digit_acc_seeds':    cp_accs,
                'correct_rate':          sum(corrects) / args.num_seeds,
                'convergence_rate':      sum(converged) / args.num_seeds,
                'convergence_epoch_mean': mean_val(valid) if valid else -1,
                'convergence_epoch_std': std_val(valid),
                'eplus_ratio_mean':      mean_val(eplus),
                'bimodal_cp':            bimodal,
                'per_seed':              seed_runs,
            }
            task_results.append(agg)

            bimodal_flag = ' [warning]' if bimodal else ''
            ce_str = f'{agg["convergence_epoch_mean"]:.1f}' if agg["convergence_epoch_mean"] != -1 else 'never'
            print(f'  n={train_n:>5}  '
                  f'cp={agg["cp_digit_acc_mean"]:.3f}±{agg["cp_digit_acc_std"]:.3f}  '
                  f'correct={agg["correct_rate"]:.0%}  '
                  f'converged={agg["convergence_rate"]:.0%}  '
                  f'conv_ep={ce_str}{bimodal_flag}')

        all_results[task] = task_results

    # ── Minimum bags: requires correct_rate > 50% AND convergence_rate > 50% ──
    print(f'\n{"=" * 70}')
    print('MINIMUM BAGS FOR RELIABLE TP DISCOVERY')
    print('(correct in majority of seeds AND converged in majority of seeds)')
    print(f'{"=" * 70}')
    min_bags_per_task = {}
    for task in args.tasks:
        min_bags = next(
            (r['train_n'] for r in all_results[task]
             if r['correct_rate'] > 0.5 and r['convergence_rate'] > 0.5),
            None
        )
        min_bags_per_task[task] = min_bags
        print(f'  {task:<12}: {min_bags if min_bags else "not achieved within tested range"}')

    # Ordering check
    ordering_confirmed = all(
        (min_bags_per_task.get(a) or 999999) <= (min_bags_per_task.get(b) or 999999)
        for a, b in [('add', 'multiply'), ('multiply', 'xor')]
        if a in min_bags_per_task and b in min_bags_per_task
    )
    print(f'\nComplexity ordering on data requirements confirmed: {ordering_confirmed}')

    # ── Save ──────────────────────────────────────────────────────────────
    save_path = os.path.join(args.save_dir, 'data_efficiency.json')
    with open(save_path, 'w') as f:
        json.dump({
            'args': vars(args),
            'results': all_results,
            'min_bags_per_task': min_bags_per_task,
            'ordering_confirmed': ordering_confirmed,
        }, f, indent=2)
    print(f'\nSaved → {save_path}')


if __name__ == '__main__':
    main()
