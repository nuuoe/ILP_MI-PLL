"""
Full training and evaluation pipeline for MI-PLL with αILP.

Supports Scenario 1 (TP inference), Scenario 2 (CP inference), and
unified joint TP+CP learning.
"""

import os
import sys
import argparse
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

# Add alphaILP paths — resolve relative to this file (src/) so the import works
# regardless of the caller's cwd.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
alphailp_path = os.path.join(_REPO_ROOT, 'alphailp')
sys.path.append(alphailp_path)
sys.path.append(os.path.join(alphailp_path, 'src'))

from nsfr import NSFReasoner
from facts_converter import FactsConverter
from logic_utils import build_infer_module, build_clause_infer_module, get_lang
from clause_generator import ClauseGenerator
from percept_mnist import MNISTPerceptionModule
from valuation import MIPLLValuationModule
from dataset_utils import MNISTMIPLLDataset
import torchvision.transforms as transforms

# Make functions available for unpickling
import dataset_utils
sys.modules['__main__'].addition = dataset_utils.addition
sys.modules['__main__'].multiplication = dataset_utils.multiplication
sys.modules['__main__'].xor_operation = dataset_utils.xor_operation
sys.modules['__main__'].TRANSITION_FUNCTIONS = dataset_utils.TRANSITION_FUNCTIONS
sys.modules['__main__'].MNISTMIPLLDataset = dataset_utils.MNISTMIPLLDataset


def get_args():
    parser = argparse.ArgumentParser(description='Train alphaILP with TP/CP/OP Semantics for MI-PLL')
    
    # Dataset arguments
    parser.add_argument('--dataset', type=str, default='add', choices=['add', 'multiply', 'xor'],
                        help='Operation type (add, multiply, xor)')
    parser.add_argument('--data-dir', type=str,
                        default=os.path.join(_REPO_ROOT, 'data', 'mipll'),
                        help='Directory containing saved datasets')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--num-samples', type=int, default=1000,
                        help='Number of samples per split (if creating new dataset)')
    parser.add_argument('--noise-ratio', type=float, default=0.3,
                        help='Noise ratio for candidate labels')
    parser.add_argument('--num-candidate-labels', type=int, default=3,
                        help='Number of candidate labels per bag')
    
    # Model arguments
    parser.add_argument('--e', type=int, default=2,
                        help='Number of entities (instances per bag)')
    parser.add_argument('--d', type=int, default=64,
                        help='Feature dimension per entity')
    parser.add_argument('--m', type=int, default=1,
                        help='Number of clauses to learn')
    parser.add_argument('--infer-step', type=int, default=3,
                        help='Number of inference steps')
    
    # Training arguments
    parser.add_argument('--scenario', type=int, default=0, choices=[0, 1, 2, 3],
                        help='Scenario: 0=unified, 1=TP inference, 2=CP inference, 3=both')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-5,
                        help='Weight decay')
    
    # Clause generation arguments (for Scenario 1)
    parser.add_argument('--n-beam', type=int, default=15,
                        help='Beam size for clause generation')
    parser.add_argument('--t-beam', type=int, default=5,
                        help='Time beam for clause generation')
    parser.add_argument('--n-max', type=int, default=100,
                        help='Maximum number of clauses to generate')
    
    # Other arguments
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--save-dir', type=str, default='results/alphailp_mipll',
                        help='Directory to save results')
    parser.add_argument('--load-model', type=str, default=None,
                        help='Path to load model from')
    parser.add_argument('--eval-only', action='store_true',
                        help='Only evaluate, do not train')
    
    return parser.parse_args()


def set_seed(seed):
    """Set random seed for reproducibility"""
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_datasets(args):
    """Load MNIST MI-PLL datasets"""
    dataset_path = os.path.join(args.data_dir, f'mnist_mipll_{args.dataset}.pt')
    
    if os.path.exists(dataset_path):
        print(f"Loading dataset from {dataset_path}...")
        # Make sure dataset_utils is available for unpickling
        import dataset_utils
        sys.modules['__main__'].addition = dataset_utils.addition
        sys.modules['__main__'].multiplication = dataset_utils.multiplication
        sys.modules['__main__'].xor_operation = dataset_utils.xor_operation
        sys.modules['__main__'].TRANSITION_FUNCTIONS = dataset_utils.TRANSITION_FUNCTIONS
        sys.modules['__main__'].MNISTMIPLLDataset = dataset_utils.MNISTMIPLLDataset
        
        dataset = torch.load(dataset_path, map_location='cpu')
        
        # Check dataset format and create splits
        if isinstance(dataset, dict) and 'train' in dataset and 'val' in dataset and 'test' in dataset:
            train_dataset = dataset['train']
            val_dataset = dataset['val']
            test_dataset = dataset['test']
        else:
            # Dataset format not as expected, create new datasets
            print("  Creating new train/val/test datasets...")
            # Add transforms for MNIST
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])
            
            train_dataset = MNISTMIPLLDataset(
                root='data', train=True, transition_fn=args.dataset,
                noise_ratio=args.noise_ratio, num_candidate_labels=args.num_candidate_labels,
                transform=transform
            )
            val_dataset = MNISTMIPLLDataset(
                root='data', train=False, transition_fn=args.dataset,
                noise_ratio=args.noise_ratio, num_candidate_labels=args.num_candidate_labels,
                transform=transform
            )
            test_dataset = MNISTMIPLLDataset(
                root='data', train=False, transition_fn=args.dataset,
                noise_ratio=args.noise_ratio, num_candidate_labels=args.num_candidate_labels,
                transform=transform
            )
    else:
        print(f"Dataset not found at {dataset_path}. Creating new dataset...")
        # Add transforms for MNIST
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        train_dataset = MNISTMIPLLDataset(
            root='data', train=True, transition_fn=args.dataset,
            noise_ratio=args.noise_ratio, num_candidate_labels=args.num_candidate_labels,
            transform=transform
        )
        val_dataset = MNISTMIPLLDataset(
            root='data', train=False, transition_fn=args.dataset,
            noise_ratio=args.noise_ratio, num_candidate_labels=args.num_candidate_labels,
            transform=transform
        )
        test_dataset = MNISTMIPLLDataset(
            root='data', train=False, transition_fn=args.dataset,
            noise_ratio=args.noise_ratio, num_candidate_labels=args.num_candidate_labels,
            transform=transform
        )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    return train_loader, val_loader, test_loader


def build_nsfr(args, lang, clauses, bk_clauses, atoms, bk, device, train=True):
    """Build NSFReasoner for MI-PLL"""
    # Create perception module
    PM = MNISTPerceptionModule(e=args.e, d=args.d, device=device, train=train)
    
    # Create valuation module (CP as neural predicate)
    VM = MIPLLValuationModule(lang=lang, device=device, dataset=args.dataset, feature_dim=args.d)
    
    # Create facts converter
    FC = FactsConverter(lang=lang, perception_module=PM, valuation_module=VM, device=device)
    
    # Build inference modules
    IM = build_infer_module(
        clauses, bk_clauses, atoms, lang,
        m=args.m, infer_step=args.infer_step, device=device, train=train
    )
    
    CIM = build_clause_infer_module(
        clauses, bk_clauses, atoms, lang,
        m=len(clauses), infer_step=args.infer_step, device=device
    )
    
    # Create NSFReasoner
    NSFR = NSFReasoner(
        perception_module=PM,
        facts_converter=FC,
        infer_module=IM,
        clause_infer_module=CIM,
        atoms=atoms,
        bk=bk,
        clauses=clauses,
        train=train
    )
    
    return NSFR


def scenario1_tp_inference(args, NSFR, lang, clauses, train_loader, device):
    """
    Scenario 1: Infer TP from OP and CP
    Use clause generator to discover the best operator
    """
    print("\n" + "="*80)
    print("SCENARIO 1: TP Inference (Operator Discovery)")
    print("="*80)
    
    # Setup mode declarations for clause generation
    # For MI-PLL, we can use empty mode declarations for now
    # In practice, you'd define these based on your language structure
    mode_declarations = []
    
    # Use Clause Generator to evaluate candidate clauses
    try:
        cgen = ClauseGenerator(
            args, NSFR, lang, train_loader,
            mode_declarations=mode_declarations, bk_clauses=[], device=device
        )
    except Exception as e:
        print(f"  Clause Generator initialization failed: {e}")
        print("   Using simplified clause evaluation...")
        # Fallback: simple evaluation
        return evaluate_clauses_simple(clauses, NSFR, train_loader, device, dataset=args.dataset)
    
    print(f"\nEvaluating {len(clauses)} candidate clauses...")
    
    # Evaluate each clause
    operator_scores = {}
    for i, clause in enumerate(clauses):
        print(f"  Clause {i+1}: {clause}")
        try:
            score = cgen.eval_clauses([clause], train_loader)
            operator_scores[clause] = score
            print(f"    Score: {score:.4f}")
        except Exception as e:
            print(f"    Error evaluating clause: {e}")
            operator_scores[clause] = -float('inf')
    
    # Select best operator
    if operator_scores:
        best_clause = max(operator_scores, key=operator_scores.get)
        best_score = operator_scores[best_clause]
        print(f"\n Best operator discovered:")
        print(f"   Clause: {best_clause}")
        print(f"   Score: {best_score:.4f}")
        return best_clause, operator_scores
    else:
        print("\n No valid clauses found")
        return None, {}


def scenario2_cp_inference(args, NSFR, train_loader, val_loader, device):
    """
    Scenario 2: Infer CP from OP and TP
    TP is fixed (known operator), learn CP neural predicate
    """
    print("\n" + "="*80)
    print("SCENARIO 2: CP Inference (Learn CP with Fixed TP)")
    print("="*80)
    
    # Get trainable parameters (CP neural predicate)
    optimizer = optim.Adam(NSFR.get_params(), lr=args.lr, weight_decay=args.weight_decay)
    
    best_val_acc = 0.0
    train_losses = []
    val_accs = []
    
    for epoch in range(args.epochs):
        # Training
        NSFR.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for batch_idx, batch in enumerate(pbar):
            if isinstance(batch, (list, tuple)) and len(batch) >= 4:
                images, true_labels, candidate_labels, instance_labels = batch[0], batch[1], batch[2], batch[3]
            elif isinstance(batch, (list, tuple)) and len(batch) >= 2:
                images, true_labels = batch[0], batch[1]
                candidate_labels, instance_labels = None, None
            else:
                images, true_labels, candidate_labels, instance_labels = batch
            
            # Handle image format
            if isinstance(images, (list, tuple)):
                img1, img2 = images
                images = (img1.to(device), img2.to(device))
            else:
                images = images.to(device)
            
            true_labels = true_labels.to(device)
            
            # Forward pass
            V_T = NSFR(images)
            
            # Extract bag_label predictions
            # Always use extract_bag_label_probs to get proper [B, num_labels] shape
            bag_preds = extract_bag_label_probs(V_T, NSFR, device, dataset=args.dataset)
            
            # bag_preds is already a normalised distribution → use NLL on log-probs
            # (not F.cross_entropy, which would add an implicit log_softmax pass).
            loss = F.nll_loss(torch.log(bag_preds + 1e-10), true_labels)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Metrics
            pred_labels = torch.argmax(bag_preds, dim=1)
            correct += (pred_labels == true_labels).sum().item()
            total += true_labels.size(0)
            total_loss += loss.item()
            
            pbar.set_postfix({'loss': loss.item(), 'acc': correct/total if total > 0 else 0})
        
        avg_loss = total_loss / len(train_loader)
        train_acc = correct / total if total > 0 else 0
        train_losses.append(avg_loss)
        
        # Validation
        NSFR.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                if isinstance(batch, (list, tuple)) and len(batch) >= 4:
                    images, true_labels = batch[0], batch[1]
                elif isinstance(batch, (list, tuple)) and len(batch) >= 2:
                    images, true_labels = batch[0], batch[1]
                else:
                    images, true_labels = batch[0], batch[1]

                if isinstance(images, (list, tuple)):
                    img1, img2 = images
                    images = (img1.to(device), img2.to(device))
                else:
                    images = images.to(device)
                
                true_labels = true_labels.to(device)
                
                V_T = NSFR(images)
                bag_preds = extract_bag_label_probs(V_T, NSFR, device, dataset=args.dataset)
                
                # Ensure 2D
                if bag_preds.dim() == 1:
                    bag_preds = bag_preds.unsqueeze(0)
                
                pred_labels = torch.argmax(bag_preds, dim=1)
                val_correct += (pred_labels == true_labels).sum().item()
                val_total += true_labels.size(0)
        
        val_acc = val_correct / val_total if val_total > 0 else 0
        val_accs.append(val_acc)
        
        print(f"  Epoch {epoch+1}: train_loss={avg_loss:.4f}, train_acc={train_acc:.4f}, "
              f"val_acc={val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # Save best model
            os.makedirs(args.save_dir, exist_ok=True)
            torch.save(NSFR.state_dict(), os.path.join(args.save_dir, 'best_model.pt'))
    
    print(f"\n CP inference complete! Best val acc: {best_val_acc:.4f}")
    return NSFR, train_losses, val_accs


DATASET_NUM_LABELS = {'add': 19, 'multiply': 82, 'xor': 16}


def extract_bag_label_probs(V_T, NSFR, device, dataset='add'):
    """Extract bag_label probabilities from valuation tensor"""
    from logic_utils import get_index_by_predname

    batch_size = V_T.size(0)
    num_labels = DATASET_NUM_LABELS.get(dataset, 19)
    
    # Find indices for bag_label atoms and map to label values
    label_to_idx = {}  # Map label value to atom index in NSFR.atoms
    
    for i, atom in enumerate(NSFR.atoms):
        if atom.pred.name == 'bag_label':
            # Extract label value from atom (e.g., label0 -> 0)
            if len(atom.terms) >= 2:
                label_term = atom.terms[1]
                if hasattr(label_term, 'name') and 'label' in label_term.name:
                    try:
                        label_val = int(label_term.name.replace('label', ''))
                        if 0 <= label_val < num_labels:
                            label_to_idx[label_val] = i
                    except:
                        pass
    
    # Create probability distribution over labels
    # CRITICAL: Must be 2D [batch_size, num_labels]
    label_probs = torch.zeros(batch_size, num_labels, device=device, dtype=torch.float32)
    
    if label_to_idx:
        # Extract probabilities for each label
        for label_val, atom_idx in label_to_idx.items():
            if atom_idx < V_T.size(1):  # Safety check
                label_probs[:, label_val] = V_T[:, atom_idx]
    else:
        # Fallback: uniform distribution
        label_probs = torch.ones(batch_size, num_labels, device=device, dtype=torch.float32) / num_labels
    
    # Normalize to ensure probabilities sum to 1
    label_probs = label_probs / (label_probs.sum(dim=1, keepdim=True) + 1e-10)
    
    # Double-check it's 2D
    assert label_probs.dim() == 2, f"Expected 2D tensor, got {label_probs.dim()}D with shape {label_probs.shape}"
    assert label_probs.size(0) == batch_size, f"Batch size mismatch: {label_probs.size(0)} != {batch_size}"
    assert label_probs.size(1) == num_labels, f"Label size mismatch: {label_probs.size(1)} != {num_labels}"
    
    return label_probs


def evaluate_clauses_simple(clauses, NSFR, train_loader, device, dataset='add'):
    """
    Evaluate candidate clauses by counting how many training bags are consistent
    with each operator hypothesis (E+/E- counting, no ClauseGenerator required).

    For each clause, the operator name ('add', 'multiply', 'xor') is detected from
    the clause string.  CP is approximated by the current perception module's argmax.
    Consistency score = fraction of bags where TP_σ(CP(x1), CP(x2)) == true label.
    """
    print("Using simplified clause evaluation (E+/E- counting)...")

    operator_fns = {
        'add':      lambda y1, y2: (y1 + y2),
        'multiply': lambda y1, y2: (y1 * y2),
        'xor':      lambda y1, y2: (y1 ^ y2),
    }

    # Collect CP argmax predictions and true labels over the whole training set once
    NSFR.eval()
    all_cp1, all_cp2, all_labels = [], [], []
    with torch.no_grad():
        for batch in train_loader:
            images = batch[0]
            true_labels = batch[1].to(device)
            if isinstance(images, (list, tuple)):
                img1, img2 = images[0].to(device), images[1].to(device)
            else:
                img1 = img2 = images.to(device)
            # Run the perception module for digit predictions
            try:
                feat1 = NSFR.perception_module(img1)
                feat2 = NSFR.perception_module(img2)
                cp1 = torch.argmax(feat1, dim=1)
                cp2 = torch.argmax(feat2, dim=1)
            except Exception:
                # Fallback: random predictions (better than constant 0.5)
                cp1 = torch.randint(0, 10, (img1.size(0),), device=device)
                cp2 = torch.randint(0, 10, (img1.size(0),), device=device)
            all_cp1.append(cp1)
            all_cp2.append(cp2)
            all_labels.append(true_labels)

    all_cp1 = torch.cat(all_cp1)
    all_cp2 = torch.cat(all_cp2)
    all_labels = torch.cat(all_labels)

    operator_scores = {}
    for clause in clauses:
        clause_str = str(clause)
        matched = False
        for op_name, op_fn in operator_fns.items():
            if op_name in clause_str:
                preds = op_fn(all_cp1, all_cp2).to(device)
                score = (preds == all_labels).float().mean().item()
                operator_scores[clause] = score
                print(f"  Clause ({op_name}): {clause_str[:60]}... → score={score:.4f}")
                matched = True
                break
        if not matched:
            operator_scores[clause] = 0.0
            print(f"  Clause (unknown op): {clause_str[:60]}... → score=0.0")

    if operator_scores:
        best_clause = max(operator_scores, key=operator_scores.get)
        print(f"\n  Best clause: {str(best_clause)[:80]} (score={operator_scores[best_clause]:.4f})")
        return best_clause, operator_scores
    return None, {}


def unified_learning(args, NSFR, lang, clauses, train_loader, val_loader, device):
    """
    Unified Learning: Jointly learn TP and CP
    """
    print("\n" + "="*80)
    print("UNIFIED LEARNING: Joint TP and CP Learning")
    print("="*80)
    
    # Step 1: Discover TP (operator)
    print("\nStep 1: Discovering TP (operator)...")
    best_clause, operator_scores = scenario1_tp_inference(
        args, NSFR, lang, clauses, train_loader, device
    )
    
    # Step 2: Learn CP with discovered TP
    if best_clause is not None:
        print("\nStep 2: Learning CP with discovered TP...")
        # Update NSFR to use best clause (simplified - in practice, rebuild NSFR)
        NSFR, train_losses, val_accs = scenario2_cp_inference(
            args, NSFR, train_loader, val_loader, device
        )
        
        print("\n Unified learning complete!")
        return NSFR, best_clause, train_losses, val_accs
    else:
        print("\n Unified learning failed: no valid operator found")
        return NSFR, None, [], []


def evaluate(NSFR, test_loader, device):
    """Evaluate model on test set"""
    print("\n" + "="*80)
    print("EVALUATION")
    print("="*80)
    
    NSFR.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                images, true_labels = batch[0], batch[1]
            else:
                images, true_labels, _, _ = batch
            
            if isinstance(images, (list, tuple)):
                img1, img2 = images
                images = (img1.to(device), img2.to(device))
            else:
                images = images.to(device)
            
            true_labels = true_labels.to(device)
            
            V_T = NSFR(images)
            bag_preds = extract_bag_label_probs(V_T, NSFR, device, dataset=args.dataset)
            
            # Ensure 2D
            if bag_preds.dim() == 1:
                bag_preds = bag_preds.unsqueeze(0)
            
            pred_labels = torch.argmax(bag_preds, dim=1)
            correct += (pred_labels == true_labels).sum().item()
            total += true_labels.size(0)
    
    accuracy = correct / total if total > 0 else 0
    print(f"\n Test Accuracy: {accuracy:.4f} ({correct}/{total})")
    return accuracy


def main():
    args = get_args()
    set_seed(args.seed)
    
    print("="*80)
    print("TP/CP/OP Semantics with alphaILP - Full Experimental Pipeline")
    print("="*80)
    print(f"Dataset: {args.dataset}")
    print(f"Scenario: {args.scenario}")
    print(f"Device: {args.device}")
    print("="*80)
    
    device = torch.device(args.device)
    
    # Load datasets
    train_loader, val_loader, test_loader = load_datasets(args)
    
    # Load language
    lark_path = os.path.join(alphailp_path, 'src', 'lark', 'exp.lark')
    lang_base_path = os.path.join(alphailp_path, 'data', 'lang')
    
    lang, clauses, bk_clauses, bk, atoms = get_lang(
        lark_path, lang_base_path, 'mnist_mipll', args.dataset
    )
    
    print(f"\nLanguage loaded:")
    print(f"  Predicates: {len(lang.preds)}")
    print(f"  Clauses: {len(clauses)}")
    print(f"  Background clauses: {len(bk_clauses)}")
    print(f"  Background atoms: {len(bk)}")
    print(f"  Ground atoms: {len(atoms)}")
    
    # Build NSFR
    NSFR = build_nsfr(args, lang, clauses, bk_clauses, atoms, bk, device, train=True)
    
    # Load model if specified
    if args.load_model:
        print(f"\nLoading model from {args.load_model}...")
        NSFR.load_state_dict(torch.load(args.load_model, map_location=device))
    
    if not args.eval_only:
        # Training
        if args.scenario == 0 or args.scenario == 1:
            # Scenario 1: TP Inference
            best_clause, operator_scores = scenario1_tp_inference(
                args, NSFR, lang, clauses, train_loader, device
            )
        
        if args.scenario == 0 or args.scenario == 2:
            # Scenario 2: CP Inference
            NSFR, train_losses, val_accs = scenario2_cp_inference(
                args, NSFR, train_loader, val_loader, device
            )
        
        if args.scenario == 0:
            # Unified Learning
            NSFR, best_clause, train_losses, val_accs = unified_learning(
                args, NSFR, lang, clauses, train_loader, val_loader, device
            )
    
    # Evaluation
    test_acc = evaluate(NSFR, test_loader, device)
    
    # Save results
    os.makedirs(args.save_dir, exist_ok=True)
    results = {
        'test_accuracy': test_acc,
        'scenario': args.scenario,
        'dataset': args.dataset,
    }
    
    import json
    with open(os.path.join(args.save_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n Results saved to {args.save_dir}")
    print("="*80)


if __name__ == '__main__':
    main()

