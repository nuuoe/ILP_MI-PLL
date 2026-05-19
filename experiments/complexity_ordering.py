"""
Hypothesis-complexity ordering: H_+ < H_× < H_⊕.

For each operator, vary CP training budget (CP quality ~30% to ~97%)
and measure TP convergence epoch. Harder operators (multiply, xor) need
better CP to converge.

Output: results/figures/complexity_ordering/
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
    p.add_argument('--cp-epoch-budgets', nargs='+', type=int,
                   default=[1, 2, 3, 5, 8, 12],
                   help='CP training epoch budgets to scan')
    p.add_argument('--epochs-tp',    type=int, default=12)
    p.add_argument('--train-n',      type=int, default=2000)
    p.add_argument('--val-n',        type=int, default=500)
    p.add_argument('--batch-size',   type=int, default=64)
    p.add_argument('--lr-cp',        type=float, default=1e-3)
    p.add_argument('--lr-tp',        type=float, default=5e-2)
    p.add_argument('--num-seeds',    type=int, default=3)
    p.add_argument('--tasks',        nargs='+', default=['add', 'multiply', 'xor'])
    p.add_argument('--save-dir',     type=str,
                   default='results/figures/complexity_ordering')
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


def train_cp_budget(task, train_loader, cp_epochs, lr):
    """Train CP for exactly cp_epochs epochs using known operator (Scenario 2)."""
    model = UnifiedMIPLLFramework(
        max_label=DATASET_MAX_LABEL[task],
        use_learnable_tp=False,
        loss_weights={'constraint': 1.0, 'cp_tp': 0.5,
                      'cp_confidence': 0.1, 'cp_entropy': 0.15, 'ilp': 0.5}
    ).to(DEVICE)
    opt = optim.Adam(model.cp_classifier.parameters(), lr=lr)

    for _ in range(cp_epochs):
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
    return model


def discover_tp(task, cp_model, train_loader, val_loader, tp_epochs, lr):
    """Run TP discovery (Scenario 1) using the given CP snapshot."""
    model = UnifiedMIPLLFramework(
        max_label=DATASET_MAX_LABEL[task],
        use_learnable_tp=True,
        loss_weights={'constraint': 0.3, 'cp_tp': 0.1,
                      'cp_confidence': 0.01, 'cp_entropy': 0.05, 'ilp': 3.0}
    ).to(DEVICE)
    model.cp_classifier.load_state_dict(cp_model.cp_classifier.state_dict())
    for p in model.cp_classifier.parameters():
        p.requires_grad_(False)

    opt = optim.Adam([model.tp.candidate_weights], lr=lr)
    tp_history = []
    convergence_epoch = -1

    for epoch in range(tp_epochs):
        model.train()
        for images, true_labels, candidate_labels, _ in train_loader:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            true_labels = true_labels.to(DEVICE)
            preds = model((img1, img2), candidate_labels=candidate_labels,
                          mode='tp_inference')
            losses = model.compute_unified_loss(preds, true_labels, candidate_labels,
                                                constraints=None)
            opt.zero_grad(); losses['total_loss'].backward(); opt.step()
            model.tp.anneal_temperature(factor=0.98, min_temp=0.1)

        w = model.tp.get_operator_weights()
        selected = max(w, key=w.get)
        tp_history.append({'epoch': epoch + 1, **w, 'selected': selected})
        if convergence_epoch == -1 and w[task] > CONVERGENCE_THRESHOLD:
            convergence_epoch = epoch + 1

    final_w = model.tp.get_operator_weights()
    return tp_history, convergence_epoch, final_w


def run_one_budget(task, cp_budget, args, train_loader, val_loader):
    """Run one (task, cp_budget) trial — single seed. Returns dict."""
    cp_model  = train_cp_budget(task, train_loader, cp_budget, args.lr_cp)
    cp_acc    = measure_digit_accuracy(cp_model, val_loader)
    tp_hist, conv_ep, final_w = discover_tp(
        task, cp_model, train_loader, val_loader, args.epochs_tp, args.lr_tp
    )
    return {
        'cp_budget':         cp_budget,
        'cp_digit_acc':      cp_acc,
        'convergence_epoch': conv_ep,
        'final_weights':     final_w,
        'correct':           max(final_w, key=final_w.get) == task,
        'tp_history':        tp_hist,
    }


def mean(vals):
    return sum(vals) / len(vals) if vals else 0.0

def std(vals):
    if len(vals) < 2:
        return 0.0
    m = mean(vals)
    return (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    print('=' * 70)
    print('Experiment: Complexity Ordering (CP-quality scan)')
    print('Redesigned: vary CP training budget to expose ordering at intermediate quality')
    print('=' * 70)
    print(f'Tasks: {args.tasks}')
    print(f'CP budgets: {args.cp_epoch_budgets}  TP epochs: {args.epochs_tp}  Seeds: {args.num_seeds}')
    print('=' * 70)

    all_results = {}

    for task in args.tasks:
        print(f'\n{"─"*70}')
        print(f'Task: {task.upper()}')
        print(f'{"─"*70}')

        task_results = []

        for cp_budget in args.cp_epoch_budgets:
            seed_results = []
            for seed_idx in range(args.num_seeds):
                set_seed(42 + seed_idx)
                train_loader, val_loader = make_loaders(
                    task, args.train_n, args.val_n, args.batch_size
                )
                r = run_one_budget(task, cp_budget, args, train_loader, val_loader)
                seed_results.append(r)

            cp_accs  = [r['cp_digit_acc']      for r in seed_results]
            conv_eps = [r['convergence_epoch']  for r in seed_results]
            corrects = [r['correct']            for r in seed_results]

            valid_conv = [e for e in conv_eps if e != -1]
            agg = {
                'cp_budget':               cp_budget,
                'cp_digit_acc_mean':       mean(cp_accs),
                'cp_digit_acc_std':        std(cp_accs),
                'convergence_epoch_mean':  mean(valid_conv) if valid_conv else -1,
                'convergence_epoch_std':   std(valid_conv),
                'convergence_rate':        len(valid_conv) / args.num_seeds,
                'correct_rate':            sum(corrects) / args.num_seeds,
                'per_seed':                seed_results,
            }
            task_results.append(agg)

            print(f'  CP budget={cp_budget:>2}  '
                  f'cp_acc={agg["cp_digit_acc_mean"]:.3f}±{agg["cp_digit_acc_std"]:.3f}  '
                  f'conv_ep={agg["convergence_epoch_mean"]:.1f}  '
                  f'conv_rate={agg["convergence_rate"]:.0%}  '
                  f'correct={agg["correct_rate"]:.0%}')

        all_results[task] = task_results

    # ── Check ordering in the intermediate CP regime (0.70 ≤ cp_acc ≤ 0.92) ──
    def find_conv_epoch_at_threshold(task_data, cp_lo=0.70, cp_hi=0.92):
        """Return mean convergence epoch for budget points in the intermediate regime."""
        in_range = [r for r in task_data
                    if cp_lo <= r['cp_digit_acc_mean'] <= cp_hi and r['convergence_epoch_mean'] != -1]
        if not in_range:
            return float('inf')
        return mean([r['convergence_epoch_mean'] for r in in_range])

    conv_at_threshold = {t: find_conv_epoch_at_threshold(all_results[t]) for t in args.tasks}
    ordering_confirmed = all(
        conv_at_threshold.get(a, 999) <= conv_at_threshold.get(b, 999)
        for a, b in [('add', 'multiply'), ('multiply', 'xor')]
        if a in conv_at_threshold and b in conv_at_threshold
    )

    # ── Summary table ──────────────────────────────────────────────────────
    print(f'\n{"=" * 70}')
    print('COMPLEXITY ORDERING — SUMMARY (intermediate CP regime 0.70–0.92)')
    print(f'{"=" * 70}')
    print(f'{"Task":<12} {"Conv ep @ 70–92% CP":>22}')
    print('-' * 40)
    for task in args.tasks:
        v = conv_at_threshold.get(task, -1)
        s = f'{v:.1f}' if v != float('inf') else 'never'
        print(f'{task:<12} {s:>22}')

    print(f'\nOrdering H_+ ≤ H_× ≤ H_⊕ confirmed: {ordering_confirmed}')
    print('(lower convergence epoch = simpler hypothesis)\n')

    # Full budget table per task
    for task in args.tasks:
        print(f'\n{task.upper()}:')
        print(f'  {"CP Budget":>10} {"CP Acc":>10} {"Conv Ep":>10} {"Conv Rate":>10} {"Correct":>10}')
        print(f'  {"-"*55}')
        for r in all_results[task]:
            ce = f'{r["convergence_epoch_mean"]:.1f}' if r['convergence_epoch_mean'] != -1 else 'never'
            print(f'  {r["cp_budget"]:>10} {r["cp_digit_acc_mean"]:>10.3f} '
                  f'{ce:>10} {r["convergence_rate"]:>10.0%} {r["correct_rate"]:>10.0%}')

    # ── Save ──────────────────────────────────────────────────────────────
    save_path = os.path.join(args.save_dir, 'complexity_ordering.json')
    with open(save_path, 'w') as f:
        json.dump({
            'args': vars(args),
            'results': all_results,
            'conv_at_threshold': {k: (v if v != float('inf') else -1)
                                  for k, v in conv_at_threshold.items()},
            'ordering_confirmed': ordering_confirmed,
        }, f, indent=2)
    print(f'\nSaved → {save_path}')


if __name__ == '__main__':
    main()
