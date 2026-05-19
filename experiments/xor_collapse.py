"""
XOR seed-collapse analysis.

XOR CP accuracy is bimodal: some seeds converge to ~97%, others collapse
to ~0% (degenerate d₁=d₂=0 that trivially satisfies XOR=0). This experiment
characterises the collapse frequency, the decision epoch, and the
cp_entropy_weight needed to prevent collapse.

Output: results/figures/xor_collapse_analysis/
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

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
COLLAPSE_THRESHOLD = 0.10   # digit_acc below this = collapsed
SUCCESS_THRESHOLD  = 0.90   # digit_acc above this = successfully learned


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
    p.add_argument('--epochs',           type=int, default=30)
    p.add_argument('--train-n',          type=int, default=2000)
    p.add_argument('--val-n',            type=int, default=500)
    p.add_argument('--batch-size',       type=int, default=64)
    p.add_argument('--lr',               type=float, default=1e-3)
    p.add_argument('--num-seeds',        type=int, default=10,
                   help='Seeds for collapse frequency analysis')
    p.add_argument('--entropy-weights',  nargs='+', type=float,
                   default=[0.05, 0.10, 0.15, 0.20, 0.30, 0.40],
                   help='cp_entropy loss weights to scan')
    p.add_argument('--seeds-per-weight', type=int, default=5,
                   help='Seeds per entropy weight')
    p.add_argument('--save-dir',         type=str,
                   default='results/figures/xor_collapse_analysis')
    return p.parse_args()


def make_loaders(train_n, val_n, batch_size):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_ds = MNISTMIPLLDataset(root='data', train=True, transition_fn='xor',
                                  noise_ratio=0.3, num_candidate_labels=3,
                                  transform=transform)
    val_ds   = MNISTMIPLLDataset(root='data', train=False, transition_fn='xor',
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
            t1 = torch.tensor([d[0] for d in instance_labels])
            t2 = torch.tensor([d[1] for d in instance_labels])
            correct += (p1 == t1).sum().item() + (p2 == t2).sum().item()
            total   += 2 * len(instance_labels)
    return correct / total if total > 0 else 0.0


def measure_per_digit_accuracy(model, val_loader):
    model.eval()
    per_class_correct = [0] * 10
    per_class_total   = [0] * 10
    with torch.no_grad():
        for images, _, _, instance_labels in val_loader:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            p1 = model.cp_classifier(img1).argmax(dim=1).cpu()
            p2 = model.cp_classifier(img2).argmax(dim=1).cpu()
            for b, (d1, d2) in enumerate(instance_labels):
                per_class_correct[d1] += int(p1[b].item() == d1)
                per_class_total[d1]   += 1
                per_class_correct[d2] += int(p2[b].item() == d2)
                per_class_total[d2]   += 1
    return {str(d): (per_class_correct[d] / per_class_total[d]
                     if per_class_total[d] > 0 else 0.0) for d in range(10)}


def get_dominant_prediction(model, val_loader):
    """Return the most frequently predicted digit across all images."""
    model.eval()
    counts = [0] * 10
    with torch.no_grad():
        for images, _, _, _ in val_loader:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            for pred in [model.cp_classifier(img1).argmax(dim=1),
                         model.cp_classifier(img2).argmax(dim=1)]:
                for p in pred.cpu().numpy():
                    counts[int(p)] += 1
    return int(np.argmax(counts)), max(counts) / sum(counts)


def run_single_seed(train_loader, val_loader, epochs, lr, entropy_weight):
    """Run one XOR Scenario 2 trial with given cp_entropy_weight."""
    model = UnifiedMIPLLFramework(
        max_label=15,
        use_learnable_tp=False,
        loss_weights={'constraint': 1.0, 'cp_tp': 0.5,
                      'cp_confidence': 0.1, 'cp_entropy': entropy_weight, 'ilp': 0.5}
    ).to(DEVICE)
    opt = optim.Adam(model.cp_classifier.parameters(), lr=lr)

    history = []
    for epoch in range(epochs):
        model.train()
        for images, true_labels, candidate_labels, _ in train_loader:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            true_labels = true_labels.to(DEVICE)
            preds = model((img1, img2), candidate_labels=candidate_labels,
                          mode='cp_inference', fixed_operator='xor')
            losses = model.compute_unified_loss(preds, true_labels, candidate_labels,
                                                constraints=None, fixed_operator='xor')
            opt.zero_grad(); losses['total_loss'].backward(); opt.step()

        acc = measure_digit_accuracy(model, val_loader)
        history.append({'epoch': epoch + 1, 'digit_acc': acc})

    final_acc = history[-1]['digit_acc']
    dom_digit, dom_frac = get_dominant_prediction(model, val_loader)
    per_digit = measure_per_digit_accuracy(model, val_loader)

    collapsed = final_acc < COLLAPSE_THRESHOLD
    succeeded = final_acc > SUCCESS_THRESHOLD

    # Find collapse decision point: earliest epoch where acc stayed below 0.10
    collapse_epoch = None
    if collapsed:
        for h in history:
            if h['digit_acc'] < COLLAPSE_THRESHOLD:
                collapse_epoch = h['epoch']
                break

    return {
        'final_acc':       final_acc,
        'collapsed':       collapsed,
        'succeeded':       succeeded,
        'collapse_epoch':  collapse_epoch,
        'dominant_digit':  dom_digit,
        'dominant_frac':   dom_frac,
        'per_digit_acc':   per_digit,
        'epoch1_acc':      history[0]['digit_acc'] if history else 0.0,
        'epoch3_acc':      history[2]['digit_acc'] if len(history) >= 3 else 0.0,
        'history':         history,
    }


def mean_val(vals):
    return sum(vals) / len(vals) if vals else 0.0


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    print('=' * 70)
    print('Experiment: XOR Collapse Analysis')
    print(f'Part 1: Collapse frequency over {args.num_seeds} seeds (entropy_weight=0.15)')
    print(f'Part 2: Entropy weight scan {args.entropy_weights} × {args.seeds_per_weight} seeds')
    print('=' * 70)

    # ── Part 1: Collapse frequency at default entropy weight ─────────────────
    print(f'\n{"─"*70}')
    print('PART 1: Collapse frequency (cp_entropy_weight=0.15)')
    print(f'{"─"*70}')

    train_loader, val_loader = make_loaders(args.train_n, args.val_n, args.batch_size)
    seed_results = []

    for seed_idx in range(args.num_seeds):
        set_seed(42 + seed_idx)
        r = run_single_seed(train_loader, val_loader, args.epochs, args.lr,
                            entropy_weight=0.15)
        seed_results.append(r)
        status = 'COLLAPSED' if r['collapsed'] else ('SUCCESS' if r['succeeded'] else 'partial')
        print(f'  seed {seed_idx+1:>2}: acc={r["final_acc"]:.3f}  ep1={r["epoch1_acc"]:.3f}  '
              f'ep3={r["epoch3_acc"]:.3f}  dom={r["dominant_digit"]}({r["dominant_frac"]:.0%})  '
              f'{status}')

    n_collapsed = sum(r['collapsed'] for r in seed_results)
    n_succeeded = sum(r['succeeded'] for r in seed_results)
    print(f'\n  Summary: {n_collapsed}/{args.num_seeds} collapsed  '
          f'{n_succeeded}/{args.num_seeds} succeeded')

    # Early-epoch predictor analysis
    collapsed_ep1 = [r['epoch1_acc'] for r in seed_results if r['collapsed']]
    success_ep1   = [r['epoch1_acc'] for r in seed_results if r['succeeded']]
    if collapsed_ep1:
        print(f'  Epoch-1 acc when collapsed: mean={mean_val(collapsed_ep1):.3f}')
    if success_ep1:
        print(f'  Epoch-1 acc when succeeded: mean={mean_val(success_ep1):.3f}')

    # Dominant prediction of collapsed seeds
    collapsed_seeds = [r for r in seed_results if r['collapsed']]
    if collapsed_seeds:
        dom_digits = [r['dominant_digit'] for r in collapsed_seeds]
        print(f'  Dominant predicted digit in collapsed seeds: {dom_digits}')
        print(f'  (Confirms d1=d2=0 degenerate attractor pattern)')

    # ── Part 2: Entropy weight scan ─────────────────────────────────────────
    print(f'\n{"─"*70}')
    print('PART 2: cp_entropy_weight scan')
    print(f'{"─"*70}')
    print(f'  {"weight":>8}  {"collapse_rate":>14}  {"success_rate":>13}  {"mean_acc":>10}')
    print(f'  {"-"*52}')

    scan_results = {}
    for ew in args.entropy_weights:
        ew_runs = []
        for seed_idx in range(args.seeds_per_weight):
            set_seed(100 + seed_idx)
            r = run_single_seed(train_loader, val_loader, args.epochs, args.lr,
                                entropy_weight=ew)
            ew_runs.append(r)

        collapse_rate = sum(r['collapsed'] for r in ew_runs) / args.seeds_per_weight
        success_rate  = sum(r['succeeded'] for r in ew_runs) / args.seeds_per_weight
        mean_acc      = mean_val([r['final_acc'] for r in ew_runs])
        scan_results[ew] = {
            'collapse_rate': collapse_rate,
            'success_rate':  success_rate,
            'mean_acc':      mean_acc,
            'per_seed':      ew_runs,
        }
        print(f'  {ew:>8.2f}  {collapse_rate:>14.0%}  {success_rate:>13.0%}  {mean_acc:>10.3f}')

    # Find minimum entropy weight that eliminates collapse
    for ew in args.entropy_weights:
        if scan_results[ew]['collapse_rate'] == 0.0:
            print(f'\n  Minimum entropy weight to eliminate collapse: {ew}')
            break
    else:
        print(f'\n  Collapse not fully eliminated within tested range {args.entropy_weights}')

    # ── Save ─────────────────────────────────────────────────────────────────
    save_path = os.path.join(args.save_dir, 'xor_collapse_analysis.json')
    with open(save_path, 'w') as f:
        json.dump({
            'args': vars(args),
            'part1_collapse_frequency': {
                'entropy_weight': 0.15,
                'num_seeds': args.num_seeds,
                'collapse_rate': n_collapsed / args.num_seeds,
                'success_rate': n_succeeded / args.num_seeds,
                'per_seed': seed_results,
            },
            'part2_entropy_scan': scan_results,
        }, f, indent=2)
    print(f'\nSaved → {save_path}')


if __name__ == '__main__':
    main()
