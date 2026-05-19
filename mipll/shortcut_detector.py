"""
Classify the failure mode of a degenerate CP run.

For runs with a large Bag-Inst gap (high bag accuracy, low instance
accuracy), identify which kind of shortcut CP has converged to:

    'constant_d=k'  : CP predicts the same digit k for most instances.
    'pair_d=(k1,k2)': CP routes everything to the (k1, k2) pair.
    'collapsed_xor' : XOR-specific d1 = d2 collapse.
    'other'         : non-degenerate but inaccurate CP.

Use:
    summary = detect_shortcut(model, val_loader)
"""
from collections import Counter
import torch


def detect_shortcut(model, val_loader, device=None,
                    dominance_threshold=0.6,
                    xor_zero_threshold=0.6):
    """Analyse CP predictions across val_loader; classify the shortcut (if any).

    Args:
        model: trained UnifiedMIPLLFramework with cp_classifier.
        val_loader: yields ((img1, img2), true_labels, candidate_labels,
                            instance_labels).
        dominance_threshold: fraction at which a constant prediction is
            considered the dominant shortcut.
        xor_zero_threshold: fraction of bags where d1 == d2 above which we
            flag the XOR-specific d1=d2 collapse.

    Returns dict with classification + diagnostic counts.
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()

    digit_counts = Counter()       # CP predictions across all instances
    pair_counts  = Counter()       # (d1, d2) per bag
    diag_d1_eq_d2 = 0              # bags where d1 == d2
    total_inst = 0
    inst_correct = 0
    n_bags = 0

    with torch.no_grad():
        for images, true_labels, _, instance_labels in val_loader:
            img1, img2 = images
            img1 = img1.to(device); img2 = img2.to(device)
            d1 = model.cp_classifier(img1).argmax(dim=1).cpu().numpy()
            d2 = model.cp_classifier(img2).argmax(dim=1).cpu().numpy()
            for i in range(len(d1)):
                a, b = int(d1[i]), int(d2[i])
                digit_counts[a] += 1
                digit_counts[b] += 1
                pair_counts[(a, b)] += 1
                if a == b:
                    diag_d1_eq_d2 += 1
                # true instance accuracy
                t_a = int(instance_labels[i][0])
                t_b = int(instance_labels[i][1])
                inst_correct += int(a == t_a) + int(b == t_b)
                total_inst += 2
                n_bags += 1

    inst_acc = inst_correct / max(1, total_inst)
    dom_digit, dom_count = digit_counts.most_common(1)[0]
    dom_frac = dom_count / max(1, total_inst)

    dom_pair, pair_count = pair_counts.most_common(1)[0]
    dom_pair_frac = pair_count / max(1, n_bags)

    diag_frac = diag_d1_eq_d2 / max(1, n_bags)

    # Classify
    if dom_frac >= dominance_threshold and inst_acc < 0.5:
        mode = f'constant_d={dom_digit}'
        dominance = dom_frac
    elif dom_pair_frac >= dominance_threshold and inst_acc < 0.5:
        mode = f'pair_d={dom_pair}'
        dominance = dom_pair_frac
    elif diag_frac >= xor_zero_threshold and inst_acc < 0.5:
        mode = 'collapsed_diagonal_d1=d2'
        dominance = diag_frac
    elif inst_acc < 0.5:
        mode = 'other_failure'
        dominance = 0.0
    else:
        mode = 'healthy'
        dominance = 0.0

    return {
        'mode':              mode,
        'dominance':         float(dominance),
        'inst_acc':          float(inst_acc),
        'dominant_digit':    int(dom_digit),
        'dominant_digit_frac': float(dom_frac),
        'dominant_pair':     [int(dom_pair[0]), int(dom_pair[1])],
        'dominant_pair_frac': float(dom_pair_frac),
        'diagonal_frac':     float(diag_frac),
        'n_bags':            int(n_bags),
    }
