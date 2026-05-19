"""
Materialise the per-bag I_TP_σ constraint records.

    I_TP_σ = ⋀_b ( CP(f, x_b^1, y_b^1) ∧ CP(f, x_b^2, y_b^2) ∧ [¬]TP_σ(y_b^1, y_b^2) = s_b )

One JSONL line per bag, with: bag_id, sigma, image_ids, sigma_pred,
true_s, satisfied, true_digits.

Use:
    from constraint_structure import emit_I_TP_records
    emit_I_TP_records(model, val_loader, out_dir, sigmas=['add','multiply','xor'])
"""
import json
import os
import torch

OPERATORS = {
    'add':      lambda a, b: a + b,
    'multiply': lambda a, b: a * b,
    'xor':      lambda a, b: a ^ b,
    'max':      lambda a, b: max(a, b),
}


def emit_I_TP_records(model, val_loader, out_dir,
                      sigmas=('add', 'multiply', 'xor'),
                      device=None,
                      file_prefix='I_TP'):
    """Emit one JSONL file per σ describing the constraint structure I_TP_σ.

    Args:
        model: trained UnifiedMIPLLFramework (uses model.cp_classifier).
        val_loader: yields ((img1, img2), true_labels, candidate_labels,
                            instance_labels).
        out_dir: directory to write {file_prefix}_{sigma}.jsonl into.
        sigmas: iterable of σ names from OPERATORS to evaluate.
        device: torch device (defaults to current model's device).
        file_prefix: filename prefix; useful when emitting for multiple checkpoints.

    Each line corresponds to one bag's contribution to I_TP_σ. The full I_TP_σ
    is the conjunction across all lines.
    """
    if device is None:
        device = next(model.parameters()).device
    os.makedirs(out_dir, exist_ok=True)
    files = {s: open(os.path.join(out_dir, f'{file_prefix}_{s}.jsonl'), 'w')
             for s in sigmas if s in OPERATORS}

    model.eval()
    bag_id = 0
    summary = {s: {'satisfied': 0, 'violated': 0} for s in files}
    try:
        with torch.no_grad():
            for images, true_labels, _, instance_labels in val_loader:
                img1, img2 = images
                img1 = img1.to(device); img2 = img2.to(device)
                d1 = model.cp_classifier(img1).argmax(dim=1).cpu().tolist()
                d2 = model.cp_classifier(img2).argmax(dim=1).cpu().tolist()
                tl = true_labels.cpu().tolist()
                for i in range(len(tl)):
                    true_d1 = int(instance_labels[i][0])
                    true_d2 = int(instance_labels[i][1])
                    for sigma, op_fn in OPERATORS.items():
                        if sigma not in files:
                            continue
                        sigma_pred = int(op_fn(int(d1[i]), int(d2[i])))
                        satisfied = (sigma_pred == int(tl[i]))
                        rec = {
                            'bag_id':      bag_id + i,
                            'sigma':       sigma,
                            'cp_pred':     [int(d1[i]), int(d2[i])],
                            'true_digits': [true_d1, true_d2],
                            'sigma_pred':  sigma_pred,
                            'true_s':      int(tl[i]),
                            'satisfied':   satisfied,
                        }
                        files[sigma].write(json.dumps(rec) + '\n')
                        summary[sigma]['satisfied' if satisfied else 'violated'] += 1
                bag_id += len(tl)
    finally:
        for f in files.values():
            f.close()

    # Aggregate counts mirror |E^+|, |E^-|.
    summary_path = os.path.join(out_dir, f'{file_prefix}_summary.json')
    with open(summary_path, 'w') as f:
        json.dump({s: {'eplus': summary[s]['satisfied'],
                       'eminus': summary[s]['violated'],
                       'score': summary[s]['satisfied'] - summary[s]['violated']}
                   for s in summary}, f, indent=2)
    return summary


def emit_I_CP_records(model, val_loader, out_dir, sigma,
                      device=None, file_prefix='I_CP'):
    """Emit I_CP records for Scenario 2.

    Under a fixed σ, each bag gives a constraint over the unknown CP outputs:
        CP(f, x_b^1, y_b^1) ∧ CP(f, x_b^2, y_b^2) ∧ TP_σ(y_b^1, y_b^2) = s_b.
    The trained CP supplies the candidate (y_b^1, y_b^2) per bag; we log
    whether those satisfy the constraint.
    """
    if device is None:
        device = next(model.parameters()).device
    if sigma not in OPERATORS:
        raise ValueError(f'Unknown sigma: {sigma}')
    op_fn = OPERATORS[sigma]
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'{file_prefix}_{sigma}.jsonl')
    sat = unsat = 0
    model.eval()
    with open(out_path, 'w') as f, torch.no_grad():
        bag_id = 0
        for images, true_labels, _, instance_labels in val_loader:
            img1, img2 = images
            img1 = img1.to(device); img2 = img2.to(device)
            d1 = model.cp_classifier(img1).argmax(dim=1).cpu().tolist()
            d2 = model.cp_classifier(img2).argmax(dim=1).cpu().tolist()
            tl = true_labels.cpu().tolist()
            for i in range(len(tl)):
                satisfied = (int(op_fn(int(d1[i]), int(d2[i]))) == int(tl[i]))
                rec = {
                    'bag_id':      bag_id + i,
                    'sigma':       sigma,
                    'cp_pred':     [int(d1[i]), int(d2[i])],
                    'true_digits': [int(instance_labels[i][0]),
                                    int(instance_labels[i][1])],
                    'true_s':      int(tl[i]),
                    'satisfied':   satisfied,
                }
                f.write(json.dumps(rec) + '\n')
                if satisfied: sat += 1
                else: unsat += 1
            bag_id += len(tl)
    with open(os.path.join(out_dir, f'{file_prefix}_{sigma}_summary.json'), 'w') as f:
        json.dump({'eplus': sat, 'eminus': unsat, 'score': sat - unsat}, f, indent=2)
    return {'eplus': sat, 'eminus': unsat}
