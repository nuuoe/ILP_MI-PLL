"""
Supervision quality scan: vary `num_candidate_labels` and measure TP
discovery stability.

TP selection uses hard argmax CP predictions to count E⁺/E⁻ bags
(discrete ILP), so it tolerates soft candidate-label noise once CP
quality exceeds ~30-40%. This experiment documents that tolerance
across cands ∈ {1, ..., 20}.

Output: results/figures/supervision_quality/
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

CAND_LEVELS = [1, 2, 3, 5, 8, 12, 20]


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
    p.add_argument('--tasks',         nargs='+', default=['add', 'multiply', 'xor'])
    p.add_argument('--cand-levels',   nargs='+', type=int, default=CAND_LEVELS)
    p.add_argument('--cp-epochs',     type=int, default=2,
                   help='CP pre-training epochs — keep small for intermediate quality')
    p.add_argument('--tp-epochs',     type=int, default=15)
    p.add_argument('--train-n',       type=int, default=2000)
    p.add_argument('--val-n',         type=int, default=500)
    p.add_argument('--batch-size',    type=int, default=64)
    p.add_argument('--lr-cp',         type=float, default=1e-3)
    p.add_argument('--lr-tp',         type=float, default=5e-2)
    p.add_argument('--num-seeds',     type=int, default=3)
    p.add_argument('--save-dir',      type=str,
                   default='results/figures/supervision_quality')
    return p.parse_args()


def make_loaders(task, num_cands, train_n, val_n, batch_size):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_ds = MNISTMIPLLDataset(root='data', train=True,  transition_fn=task,
                                  noise_ratio=0.3, num_candidate_labels=num_cands,
                                  transform=transform)
    val_ds   = MNISTMIPLLDataset(root='data', train=False, transition_fn=task,
                                  noise_ratio=0.3, num_candidate_labels=num_cands,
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


def run_one(task, num_cands, args):
    """
    Intermediate CP pre-training (cp_epochs=2) then TP discovery with
    num_cands candidate labels. The intermediate CP quality creates a regime
    where candidate label noise can genuinely affect TP discovery.
    """
    # Use 3-candidate loaders for CP training (standard condition)
    train_cp, val_loader = make_loaders(task, 3, args.train_n, args.val_n, args.batch_size)

    # Phase 1: Intermediate CP training (known TP, few epochs)
    cp_model = UnifiedMIPLLFramework(
        max_label=DATASET_MAX_LABEL[task],
        use_learnable_tp=False,
        loss_weights={'constraint': 1.0, 'cp_tp': 0.5,
                      'cp_confidence': 0.1, 'cp_entropy': 0.15, 'ilp': 0.5}
    ).to(DEVICE)
    opt_cp = optim.Adam(cp_model.cp_classifier.parameters(), lr=args.lr_cp)
    for _ in range(args.cp_epochs):
        cp_model.train()
        for images, true_labels, candidate_labels, _ in train_cp:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            true_labels = true_labels.to(DEVICE)
            preds = cp_model((img1, img2), candidate_labels=candidate_labels,
                             mode='cp_inference', fixed_operator=task)
            losses = cp_model.compute_unified_loss(preds, true_labels, candidate_labels,
                                                   constraints=None, fixed_operator=task)
            opt_cp.zero_grad(); losses['total_loss'].backward(); opt_cp.step()

    cp_digit_acc = measure_digit_accuracy(cp_model, val_loader)

    # Phase 2: TP discovery with num_cands candidate labels (varying quality)
    train_tp, _ = make_loaders(task, num_cands, args.train_n, args.val_n, args.batch_size)

    tp_model = UnifiedMIPLLFramework(
        max_label=DATASET_MAX_LABEL[task],
        use_learnable_tp=True,
        loss_weights={'constraint': 0.3, 'cp_tp': 0.1,
                      'cp_confidence': 0.01, 'cp_entropy': 0.05, 'ilp': 3.0}
    ).to(DEVICE)
    tp_model.cp_classifier.load_state_dict(cp_model.cp_classifier.state_dict())
    for p in tp_model.cp_classifier.parameters():
        p.requires_grad_(False)

    opt_tp = optim.Adam([tp_model.tp.candidate_weights], lr=args.lr_tp)
    convergence_epoch = -1
    for epoch in range(args.tp_epochs):
        tp_model.train()
        for images, true_labels, candidate_labels, _ in train_tp:
            img1, img2 = images
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            true_labels = true_labels.to(DEVICE)
            preds = tp_model((img1, img2), candidate_labels=candidate_labels,
                             mode='tp_inference')
            losses = tp_model.compute_unified_loss(preds, true_labels, candidate_labels,
                                                   constraints=None)
            opt_tp.zero_grad(); losses['total_loss'].backward(); opt_tp.step()
            tp_model.tp.anneal_temperature(factor=0.98, min_temp=0.1)

        w = tp_model.tp.get_operator_weights()
        if convergence_epoch == -1 and w[task] > CONVERGENCE_THRESHOLD:
            convergence_epoch = epoch + 1

    final_w    = tp_model.tp.get_operator_weights()
    discovered = max(final_w, key=final_w.get)
    return {
        'num_cands':         num_cands,
        'cp_digit_acc':      cp_digit_acc,
        'discovered_op':     discovered,
        'correct':           discovered == task,
        'converged':         convergence_epoch != -1,
        'convergence_epoch': convergence_epoch,
        'final_weights':     final_w,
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
    print('Experiment: Supervision Quality Scan (num_candidate_labels)')
    print(f'Intermediate CP pre-training: {args.cp_epochs} epochs')
    print(f'Then TP discovery varying candidate labels: {args.cand_levels}')
    print(f'Seeds: {args.num_seeds}  TP epochs: {args.tp_epochs}')
    print('Expected: more candidates → slower/failing TP convergence')
    print('=' * 70)

    all_results = {}

    for task in args.tasks:
        print(f'\n{"─"*70}')
        print(f'Task: {task.upper()}')
        print(f'{"─"*70}')
        task_results = []

        for num_cands in args.cand_levels:
            seed_runs = []
            for seed_idx in range(args.num_seeds):
                set_seed(42 + seed_idx)
                r = run_one(task, num_cands, args)
                seed_runs.append(r)

            cp_accs   = [r['cp_digit_acc']      for r in seed_runs]
            corrects  = [r['correct']            for r in seed_runs]
            converged = [r['converged']          for r in seed_runs]
            conv_eps  = [r['convergence_epoch']  for r in seed_runs]
            valid     = [e for e in conv_eps if e != -1]

            agg = {
                'num_cands':              num_cands,
                'cp_digit_acc_mean':      mean_val(cp_accs),
                'cp_digit_acc_std':       std_val(cp_accs),
                'correct_rate':           sum(corrects) / args.num_seeds,
                'convergence_rate':       sum(converged) / args.num_seeds,
                'convergence_epoch_mean': mean_val(valid) if valid else -1,
                'convergence_epoch_std':  std_val(valid),
                'per_seed':               seed_runs,
            }
            task_results.append(agg)

            ce_s = f'{agg["convergence_epoch_mean"]:.1f}' if agg['convergence_epoch_mean'] != -1 else 'never'
            print(f'  cands={num_cands:>3}  '
                  f'cp={agg["cp_digit_acc_mean"]:.3f}±{agg["cp_digit_acc_std"]:.3f}  '
                  f'correct={agg["correct_rate"]:.0%}  '
                  f'converged={agg["convergence_rate"]:.0%}  '
                  f'conv_ep={ce_s}')

        all_results[task] = task_results

    # ── Degradation summary ───────────────────────────────────────────────
    print(f'\n{"=" * 70}')
    print('SUPERVISION QUALITY DEGRADATION SUMMARY')
    print(f'cp pre-trained for {args.cp_epochs} epochs (intermediate quality)')
    print(f'{"=" * 70}')
    print(f'{"Task":<12} {"cands=1":>10} {"cands=3":>10} {"cands=8":>10} '
          f'{"cands=20":>10} {"degrades?":>10}')
    print('-' * 60)

    for task in args.tasks:
        def get_conv(nc):
            r = next((x for x in all_results[task] if x['num_cands'] == nc), None)
            return r['convergence_rate'] if r else 0.0
        def get_ce(nc):
            r = next((x for x in all_results[task] if x['num_cands'] == nc), None)
            ce = r['convergence_epoch_mean'] if r else -1
            return f'{ce:.1f}' if ce != -1 else 'never'
        degrades = get_conv(1) > get_conv(20)
        print(f'{task:<12} {get_ce(1):>10} {get_ce(3):>10} {get_ce(8):>10} '
              f'{get_ce(20):>10} {str(degrades):>10}')

    # ── Save ─────────────────────────────────────────────────────────────
    save_path = os.path.join(args.save_dir, 'supervision_quality.json')
    with open(save_path, 'w') as f:
        json.dump({'args': vars(args), 'results': all_results}, f, indent=2)
    print(f'\nSaved → {save_path}')


if __name__ == '__main__':
    main()
