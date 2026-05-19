"""
MI-PLL with TP/CP/OP Semantics using AlphaILP
Implements both Scenario 1 (TP Inference) and Scenario 2 (CP Inference)
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
from typing import *
from tqdm import tqdm
import itertools

# Add alphaILP paths — resolve relative to this file (mipll/) so the import works
# regardless of the caller's cwd.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
alphailp_path = os.path.join(_REPO_ROOT, 'alphailp')
sys.path.append(alphailp_path)
sys.path.append(os.path.join(alphailp_path, 'src'))

from src.fol.data_utils import DataUtils
from src.logic_utils import get_lang, build_infer_module, build_clause_infer_module, generate_atoms
from src.fol.language import Language, DataType
from src.facts_converter import FactsConverter
from src.nsfr import NSFReasoner
from src.mode_declaration import get_mode_declarations, ModeDeclaration, ModeTerm
from src.clause_generator import ClauseGenerator
from src.fol.logic import Predicate, Const, Atom, Clause, Var


# ============================================================================
# Scenario 1: Inferring TP from OP and CP
# ============================================================================

def setup_scenario1_language(operator_candidates=['add', 'multiply', 'xor', 'max'], dataset='add'):
    """
    Setup language files for Scenario 1: Inferring TP from OP and CP
    
    Creates:
    - Predicates: tp, op, cp
    - Background knowledge: facts for each candidate operator
    - Initial clauses encoding H_TP
    """
    lang_base_path = os.path.join(alphailp_path, 'data', 'lang')
    dataset_type = 'mnist_mipll'
    dataset_dir = os.path.join(lang_base_path, dataset_type, dataset)
    
    os.makedirs(dataset_dir, exist_ok=True)
    
    # Create predicate definitions
    with open(os.path.join(dataset_dir, 'preds.txt'), 'w') as f:
        f.write('tp:2:label_list,label\n')  # TP([y_1, ..., y_M], s)
        f.write('op:2:bag,label\n')        # OP(x, s) - weak supervision
        # Background TP facts for candidate operators
        f.write('tp_add:2:label_list,label\n')
        f.write('tp_multiply:2:label_list,label\n')
        f.write('tp_xor:2:label_list,label\n')
        f.write('tp_max:2:label_list,label\n')
    
    # Neural predicates (learned)
    with open(os.path.join(dataset_dir, 'neural_preds.txt'), 'w') as f:
        f.write('cp:3:function,instance,label\n')  # CP(f_i, x_i, y_i)
        f.write('in:2:instance,bag\n')            # Instance in bag
    
    # Constants
    with open(os.path.join(dataset_dir, 'consts.txt'), 'w') as f:
        f.write('instance:inst0,inst1\n')
        f.write('function:digit_classifier\n')
        f.write('bag:bag\n')
        
        # Label range depends on operator
        if dataset == 'add':
            labels = ','.join([str(i) for i in range(19)])  # 0-18
        elif dataset == 'multiply':
            labels = ','.join([str(i) for i in range(82)])  # 0-81
        elif dataset == 'xor':
            labels = ','.join([str(i) for i in range(16)])  # 0-15
        else:
            labels = ','.join([str(i) for i in range(100)])
        
        f.write(f'label:{labels}\n')
        f.write('label_list:[]\n')  # Placeholder for list representation
    
    # Background knowledge: facts for each candidate operator
    bk_content = []
    for op in operator_candidates:
        if op == 'add':
            for i in range(10):
                for j in range(10):
                    result = i + j
                    bk_content.append(f'tp_add([{i},{j}],{result}).\n')
        elif op == 'multiply':
            for i in range(10):
                for j in range(10):
                    result = i * j
                    bk_content.append(f'tp_multiply([{i},{j}],{result}).\n')
        elif op == 'xor':
            for i in range(10):
                for j in range(10):
                    result = i ^ j
                    bk_content.append(f'tp_xor([{i},{j}],{result}).\n')
        elif op == 'max':
            for i in range(10):
                for j in range(10):
                    result = max(i, j)
                    bk_content.append(f'tp_max([{i},{j}],{result}).\n')
    
    with open(os.path.join(dataset_dir, 'bk.txt'), 'w') as f:
        f.writelines(bk_content)
    
    # Initial clause encoding H_TP
    # H_TP: (OP(x, s) ∧ ∧ CP(f_i, x_i, y_i)) ⇒ TP([y_1, ..., y_M], s)
    with open(os.path.join(dataset_dir, 'clauses.txt'), 'w') as f:
        # Simplified clause structure
        f.write('tp([Y1,Y2],S):-op(Bag,S),cp(digit_classifier,I1,Y1),cp(digit_classifier,I2,Y2),in(I1,Bag),in(I2,Bag).\n')
    
    # Empty background clauses (will be populated during operator search)
    with open(os.path.join(dataset_dir, 'bk_clauses.txt'), 'w') as f:
        pass
    
    return lang_base_path, dataset_type, dataset_dir


def generate_positive_negative_examples(dataset, cp_predictions, true_operator):
    """
    Generate E^+ and E^- based on consistency with operators
    
    E^+ = {(x, s) | OP(x, s) ∧ ∧ CP(f, x_i, y_i) ∧ TP([y_1, ..., y_M], s)}
    E^- = {(x, s) | OP(x, s) ∧ ∧ CP(f, x_i, y_i) ∧ ¬TP([y_1, ..., y_M], s)}
    """
    E_plus = {op: [] for op in ['add', 'multiply', 'xor', 'max']}
    E_minus = {op: [] for op in ['add', 'multiply', 'xor', 'max']}
    
    for bag_idx, (bag_data, true_label, candidate_labels, instance_labels) in enumerate(dataset):
        # Get CP predictions for instances
        cp1 = cp_predictions[bag_idx][0]  # First instance digit
        cp2 = cp_predictions[bag_idx][1]  # Second instance digit
        
        # Check consistency with each operator
        for operator in ['add', 'multiply', 'xor', 'max']:
            if operator == 'add':
                computed = cp1 + cp2
            elif operator == 'multiply':
                computed = cp1 * cp2
            elif operator == 'xor':
                computed = cp1 ^ cp2
            elif operator == 'max':
                computed = max(cp1, cp2)
            
            # Check if computed matches observed label
            if computed == true_label:
                E_plus[operator].append({
                    'bag_idx': bag_idx,
                    'bag_data': bag_data,
                    'op_label': true_label,
                    'cp_values': [cp1, cp2],
                    'operator': operator
                })
            else:
                E_minus[operator].append({
                    'bag_idx': bag_idx,
                    'bag_data': bag_data,
                    'op_label': true_label,
                    'cp_values': [cp1, cp2],
                    'operator': operator
                })
    
    return E_plus, E_minus


def evaluate_operator_consistency(operator, E_plus, E_minus):
    """
    Evaluate operator σ by computing consistency score
    
    Score = |E^+ satisfied| - |E^- satisfied|
    """
    satisfied_plus = len(E_plus[operator])
    satisfied_minus = len(E_minus[operator])
    
    # Consistency score
    score = satisfied_plus - satisfied_minus
    
    # Also compute ratio
    total = satisfied_plus + satisfied_minus
    ratio = satisfied_plus / total if total > 0 else 0.0
    
    return {
        'operator': operator,
        'score': score,
        'plus_count': satisfied_plus,
        'minus_count': satisfied_minus,
        'ratio': ratio,
        'total': total
    }


def select_best_operator(operator_candidates, E_plus, E_minus):
    """
    Select operator with highest consistency score
    
    max_H (|E^+ satisfied| - |E^- satisfied|)
    """
    scores = {}
    for operator in operator_candidates:
        scores[operator] = evaluate_operator_consistency(operator, E_plus, E_minus)
    
    # Select operator with highest score
    best_operator = max(scores, key=lambda k: scores[k]['score'])
    
    return best_operator, scores


def train_scenario1(args, train_dataset, cp_predictions, true_operator=None):
    """
    Scenario 1: Inferring TP from OP and CP
    
    Steps:
    1. Generate positive/negative examples
    2. Evaluate each candidate operator
    3. Select best operator
    4. Train NSFR with selected operator
    """
    print("\n" + "="*60)
    print("Scenario 1: Inferring TP from OP and CP")
    print("="*60)
    
    # Step 1: Setup language
    lang_base_path, dataset_type, dataset_dir = setup_scenario1_language(
        operator_candidates=['add', 'multiply', 'xor', 'max'],
        dataset=args.dataset
    )
    
    # Step 2: Generate examples
    print("\nGenerating positive/negative examples...")
    E_plus, E_minus = generate_positive_negative_examples(
        train_dataset, cp_predictions, true_operator
    )
    
    # Print statistics
    for op in ['add', 'multiply', 'xor', 'max']:
        print(f"  {op.upper()}: E^+ = {len(E_plus[op])}, E^- = {len(E_minus[op])}")
    
    # Step 3: Evaluate operators
    print("\nEvaluating candidate operators...")
    best_operator, scores = select_best_operator(
        ['add', 'multiply', 'xor', 'max'], E_plus, E_minus
    )
    
    print("\nOperator Evaluation Results:")
    for op, result in scores.items():
        print(f"  {op.upper()}: Score={result['score']}, "
              f"E^+={result['plus_count']}, E^-={result['minus_count']}, "
              f"Ratio={result['ratio']:.3f}")
    
    print(f"\nSelected operator: {best_operator.upper()}")
    
    if true_operator and best_operator != true_operator:
        print(f"Warning: Selected {best_operator} but true operator is {true_operator}")
    elif true_operator:
        print(f"Correctly identified true operator: {true_operator}")
    
    # Step 4: Load language and build NSFR
    print("\nBuilding NSFR with selected operator...")
    lark_path = os.path.join(alphailp_path, 'src', 'lark', 'exp.lark')
    
    try:
        lang, clauses, bk_clauses, bk, atoms = get_lang(
            lark_path, lang_base_path, dataset_type, args.dataset
        )
        
        # TODO: Integrate with NSFR training
        # For now, return the selected operator and scores
        return {
            'best_operator': best_operator,
            'scores': scores,
            'E_plus': E_plus,
            'E_minus': E_minus
        }
    except Exception as e:
        print(f"Error loading language: {e}")
        return {
            'best_operator': best_operator,
            'scores': scores,
            'error': str(e)
        }


# ============================================================================
# Scenario 2: Inferring CP from OP and TP
# ============================================================================

def setup_scenario2_language(fixed_operator='add', dataset='add'):
    """
    Setup language files for Scenario 2: Inferring CP from OP and TP
    
    TP is now FIXED (background knowledge)
    CP is the target to be learned
    """
    lang_base_path = os.path.join(alphailp_path, 'data', 'lang')
    dataset_type = 'mnist_mipll'
    dataset_dir = os.path.join(lang_base_path, dataset_type, f'{dataset}_scenario2')
    
    os.makedirs(dataset_dir, exist_ok=True)
    
    # Predicates
    with open(os.path.join(dataset_dir, 'preds.txt'), 'w') as f:
        f.write('op:2:bag,label\n')
        f.write('tp:2:label_list,label\n')
        if fixed_operator == 'add':
            f.write('add:3:label,label,label\n')
        elif fixed_operator == 'multiply':
            f.write('multiply:3:label,label,label\n')
        elif fixed_operator == 'xor':
            f.write('xor:3:label,label,label\n')
        elif fixed_operator == 'max':
            f.write('max:3:label,label,label\n')
    
    # Neural predicates (CP is learned)
    with open(os.path.join(dataset_dir, 'neural_preds.txt'), 'w') as f:
        f.write('cp:3:function,instance,label\n')
        f.write('in:2:instance,bag\n')
    
    # Constants
    with open(os.path.join(dataset_dir, 'consts.txt'), 'w') as f:
        f.write('instance:inst0,inst1\n')
        f.write('function:digit_classifier\n')
        f.write('bag:bag\n')
        
        if dataset == 'add':
            labels = ','.join([str(i) for i in range(19)])
        elif dataset == 'multiply':
            labels = ','.join([str(i) for i in range(82)])
        elif dataset == 'xor':
            labels = ','.join([str(i) for i in range(16)])
        else:
            labels = ','.join([str(i) for i in range(100)])
        
        f.write(f'label:{labels}\n')
    
    # Background knowledge: Fixed TP operator
    with open(os.path.join(dataset_dir, 'bk_clauses.txt'), 'w') as f:
        if fixed_operator == 'add':
            f.write('tp([Y1,Y2],S):-add(Y1,Y2,S).\n')
        elif fixed_operator == 'multiply':
            f.write('tp([Y1,Y2],S):-multiply(Y1,Y2,S).\n')
        elif fixed_operator == 'xor':
            f.write('tp([Y1,Y2],S):-xor(Y1,Y2,S).\n')
        elif fixed_operator == 'max':
            f.write('tp([Y1,Y2],S):-max(Y1,Y2,S).\n')
    
    # Background facts for the operator
    bk_content = []
    if fixed_operator == 'add':
        for i in range(10):
            for j in range(10):
                result = i + j
                bk_content.append(f'add({i},{j},{result}).\n')
    elif fixed_operator == 'multiply':
        for i in range(10):
            for j in range(10):
                result = i * j
                bk_content.append(f'multiply({i},{j},{result}).\n')
    elif fixed_operator == 'xor':
        for i in range(10):
            for j in range(10):
                result = i ^ j
                bk_content.append(f'xor({i},{j},{result}).\n')
    elif fixed_operator == 'max':
        for i in range(10):
            for j in range(10):
                result = max(i, j)
                bk_content.append(f'max({i},{j},{result}).\n')
    
    with open(os.path.join(dataset_dir, 'bk.txt'), 'w') as f:
        f.writelines(bk_content)
    
    # Clauses encoding H_CP
    # H_CP: (OP(x, s) ∧ TP([y_1, ..., y_M], s)) ⇒ ∧ CP(f_i, x_i, y_i)
    with open(os.path.join(dataset_dir, 'clauses.txt'), 'w') as f:
        f.write('cp(digit_classifier,I1,Y1):-op(Bag,S),tp([Y1,Y2],S),in(I1,Bag),in(I2,Bag).\n')
        f.write('cp(digit_classifier,I2,Y2):-op(Bag,S),tp([Y1,Y2],S),in(I1,Bag),in(I2,Bag).\n')
    
    return lang_base_path, dataset_type, f'{dataset}_scenario2'


def create_constraint_structure(dataset, fixed_operator):
    """
    Create constraint structure I_CP from examples
    
    For each bag: TP_σ(CP(x_1), CP(x_2)) = OP(bag)
    """
    constraints = []
    
    for bag_idx, (bag_data, true_label, candidate_labels, instance_labels) in enumerate(dataset):
        constraint = {
            'bag_idx': bag_idx,
            'bag_data': bag_data,
            'op_label': true_label,
            'operator': fixed_operator,
            'instance_labels': instance_labels  # Ground truth for evaluation
        }
        constraints.append(constraint)
    
    return constraints


def compute_constraint_loss(cp_predictions, constraints, fixed_operator):
    """
    Compute loss that enforces constraint satisfaction
    
    Loss = Σ (TP_σ(CP(x_1), CP(x_2)) - OP(bag))^2
    """
    total_loss = 0.0
    satisfied = 0
    
    for constraint in constraints:
        bag_idx = constraint['bag_idx']
        target = constraint['op_label']
        
        # Get CP predictions for instances in this bag
        cp1 = cp_predictions[bag_idx][0]
        cp2 = cp_predictions[bag_idx][1]
        
        # Compute transition using fixed operator
        if fixed_operator == 'add':
            computed = cp1 + cp2
        elif fixed_operator == 'multiply':
            computed = cp1 * cp2
        elif fixed_operator == 'xor':
            computed = cp1 ^ cp2
        elif fixed_operator == 'max':
            computed = max(cp1, cp2)
        else:
            computed = 0
        
        # Loss: difference between computed and observed
        loss = (computed - target) ** 2
        total_loss += loss
        
        # Check if constraint is satisfied
        if computed == target:
            satisfied += 1
    
    constraint_satisfaction_rate = satisfied / len(constraints) if constraints else 0.0
    
    return total_loss, constraint_satisfaction_rate, satisfied


def train_scenario2(args, train_dataset, fixed_operator, cp_predictions=None):
    """
    Scenario 2: Inferring CP from OP and TP
    
    Steps:
    1. Fix TP_σ (known transition operator)
    2. Create constraint structure
    3. Learn CP to satisfy constraints
    """
    print("\n" + "="*60)
    print(f"Scenario 2: Inferring CP from OP and TP (Fixed operator: {fixed_operator})")
    print("="*60)
    
    # Step 1: Setup language with fixed TP
    lang_base_path, dataset_type, dataset = setup_scenario2_language(
        fixed_operator=fixed_operator,
        dataset=args.dataset
    )
    
    # Step 2: Create constraint structure
    print("\nCreating constraint structure...")
    constraints = create_constraint_structure(train_dataset, fixed_operator)
    print(f"  Created {len(constraints)} constraints")
    
    # Step 3: Evaluate constraint satisfaction
    if cp_predictions is not None:
        print("\nEvaluating constraint satisfaction with current CP predictions...")
        loss, satisfaction_rate, satisfied = compute_constraint_loss(
            cp_predictions, constraints, fixed_operator
        )
        print(f"  Constraint satisfaction rate: {satisfaction_rate:.3f} ({satisfied}/{len(constraints)})")
        print(f"  Total constraint loss: {loss:.4f}")
    
    # Step 4: Load language and build NSFR
    print("\nBuilding NSFR for CP learning...")
    lark_path = os.path.join(alphailp_path, 'src', 'lark', 'exp.lark')
    
    try:
        lang, clauses, bk_clauses, bk, atoms = get_lang(
            lark_path, lang_base_path, dataset_type, dataset
        )
        
        # TODO: Integrate with NSFR training for CP
        return {
            'fixed_operator': fixed_operator,
            'constraints': constraints,
            'constraint_satisfaction_rate': satisfaction_rate if cp_predictions else None
        }
    except Exception as e:
        print(f"Error loading language: {e}")
        return {
            'fixed_operator': fixed_operator,
            'constraints': constraints,
            'error': str(e)
        }


# ============================================================================
# Main Integration
# ============================================================================

def run_full_pipeline(args, train_dataset, test_dataset, true_operator=None):
    """
    Run complete pipeline: Scenario 1 → Scenario 2
    
    1. Scenario 1: Infer TP (operator selection)
    2. Scenario 2: Infer CP (constraint satisfaction)
    """
    print("\n" + "="*80)
    print("MI-PLL with TP/CP/OP Semantics - Full Pipeline")
    print("="*80)
    
    # Initialize CP predictions (from a simple classifier or random)
    # In practice, this would come from a neural network
    print("\nInitializing CP predictions...")
    cp_predictions = []
    for bag_idx, (bag_data, true_label, candidate_labels, instance_labels) in enumerate(train_dataset):
        # For demonstration, use ground truth instance labels
        # In practice, these would be neural network predictions
        cp_predictions.append(instance_labels)
    
    # Scenario 1: Infer TP
    scenario1_results = train_scenario1(
        args, train_dataset, cp_predictions, true_operator
    )
    
    best_operator = scenario1_results['best_operator']
    
    # Scenario 2: Infer CP with fixed TP
    scenario2_results = train_scenario2(
        args, train_dataset, best_operator, cp_predictions
    )
    
    # Summary
    print("\n" + "="*80)
    print("Pipeline Summary")
    print("="*80)
    print(f"Scenario 1 - Selected Operator: {best_operator.upper()}")
    if scenario1_results.get('scores'):
        for op, result in scenario1_results['scores'].items():
            print(f"  {op.upper()}: Score={result['score']}, Ratio={result['ratio']:.3f}")
    
    if scenario2_results.get('constraint_satisfaction_rate') is not None:
        print(f"\nScenario 2 - Constraint Satisfaction Rate: "
              f"{scenario2_results['constraint_satisfaction_rate']:.3f}")
    
    return {
        'scenario1': scenario1_results,
        'scenario2': scenario2_results
    }


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    # Example configuration
    class Args:
        dataset = 'add'  # or 'multiply', 'xor'
        dataset_type = 'mnist_mipll'
        batch_size = 32
        epochs = 10
        lr = 1e-2
        infer_step = 3
        e = 2  # Number of instances per bag
    
    args = Args()
    
    # Load dataset (assuming it exists)
    # train_dataset, test_dataset = load_mipll_datasets(args.dataset)
    
    # Run pipeline
    # results = run_full_pipeline(args, train_dataset, test_dataset, true_operator=args.dataset)
    
    print("Prototype ready! Import this module and use:")
    print("  - train_scenario1() for TP inference")
    print("  - train_scenario2() for CP inference")
    print("  - run_full_pipeline() for complete pipeline")

