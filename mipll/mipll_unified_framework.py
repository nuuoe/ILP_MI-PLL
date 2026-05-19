"""
Unified MI-PLL framework: joint TP+CP learning with bidirectional
CP↔TP↔OP reasoning and learnable operator selection (LearnableTP).
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import *
from tqdm import tqdm
import random
import json
from collections import defaultdict
import itertools

# Add alphaILP paths — resolve relative to this file (src/) so the import works
# regardless of the caller's cwd.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
alphailp_path = os.path.join(_REPO_ROOT, 'alphailp')
sys.path.append(alphailp_path)
sys.path.append(os.path.join(alphailp_path, 'src'))

# Optional imports from prototype (not required for unified framework)
try:
    from mipll_alphailp_prototype import (
        setup_scenario1_language,
        setup_scenario2_language,
        generate_positive_negative_examples,
        create_constraint_structure,
    )
except ImportError:
    # These are not needed for the unified framework
    pass


# ============================================================================
# Learnable Transition Predicate (Structure Discovery)
# ============================================================================

# Hard operator functions used by LearnableTP. Centralised so the candidate set
# can be configured.
OPERATOR_FNS = {
    'add':      lambda y1, y2: y1 + y2,
    'multiply': lambda y1, y2: y1 * y2,
    'xor':      lambda y1, y2: y1 ^ y2,
    'max':      lambda y1, y2: torch.maximum(y1, y2),
    'min':      lambda y1, y2: torch.minimum(y1, y2),
}


class LearnableTP(nn.Module):
    """
    Learnable Transition Predicate with Gumbel-softmax operator selection.

    Theory: TP is a relational symbol — ILP must SELECT the best σ from candidates,
    not blend them.  Gumbel-softmax implements differentiable hard selection during
    training and hard argmax at inference, so gradients push weights toward one operator.

    The candidate set is configurable via `candidate_operators` (default
    ['add', 'multiply', 'xor'] matches the original 3-op behaviour). Supports
    varying-|B| experiments (e.g. background_knowledge_size).
    """
    def __init__(self, max_label=18, hidden_dim=64, candidate_operators=None):
        super().__init__()
        self.max_label = max_label
        self.candidate_operators = list(candidate_operators or ['add', 'multiply', 'xor'])
        for op in self.candidate_operators:
            if op not in OPERATOR_FNS:
                raise ValueError(f'Unknown operator in candidate_operators: {op!r}. '
                                 f'Available: {list(OPERATOR_FNS)}')
        K = len(self.candidate_operators)

        # Logits over candidate operators (learnable).  Initialised to zero = uniform.
        self.candidate_weights = nn.Parameter(torch.zeros(K))

        # Temperature for Gumbel-softmax — annealed externally via anneal_temperature().
        # Stored as a buffer so it is saved/loaded with the model but is NOT a gradient param.
        self.register_buffer('temperature', torch.tensor(1.0))

        # Aggregator MLP retained for checkpoint compatibility with older saved
        # models; not used in the current forward path.
        self.aggregator = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, max_label + 1)
        )

    def anneal_temperature(self, factor=0.95, min_temp=0.1):
        """Anneal Gumbel temperature toward a hard selection (call once per epoch)."""
        self.temperature.clamp_(min=min_temp).mul_(factor)

    def forward(self, instance_labels, mode='learned'):
        """
        Compute bag-label distribution via Gumbel-softmax operator selection.

        During training: straight-through Gumbel-softmax → differentiable hard selection.
        During eval: argmax → hard selection of the single best operator.

        Args:
            instance_labels: LongTensor [B, 2] — argmax CP predictions
            mode: kept for API compatibility; always uses Gumbel path now

        Returns:
            bag_probs: FloatTensor [B, max_label+1]
        """
        batch_size = instance_labels.size(0)
        device = instance_labels.device
        K = len(self.candidate_operators)

        y1 = instance_labels[:, 0].long()
        y2 = instance_labels[:, 1].long()

        # One-hot bag-label distribution for each candidate operator, stacked.
        per_op_dists = []
        for op_name in self.candidate_operators:
            res = OPERATOR_FNS[op_name](y1, y2).clamp(0, self.max_label)
            per_op_dists.append(F.one_hot(res.long(), self.max_label + 1).float())
        stacked = torch.stack(per_op_dists, dim=1)   # [B, K, max_label+1]

        if self.training:
            # Straight-through Gumbel-softmax over K candidates.
            logits = self.candidate_weights.unsqueeze(0).expand(batch_size, -1)
            op_onehot = F.gumbel_softmax(logits, tau=self.temperature.clamp(min=0.1),
                                          hard=True)                       # [B, K]
        else:
            op_idx = torch.argmax(self.candidate_weights)
            op_onehot = F.one_hot(
                torch.full((batch_size,), op_idx, dtype=torch.long, device=device), K
            ).float()

        bag_probs = (op_onehot.unsqueeze(-1) * stacked).sum(dim=1)         # [B, max_label+1]
        bag_probs = bag_probs / (bag_probs.sum(dim=1, keepdim=True) + 1e-10)
        return bag_probs
    
    def predict_operator(self, instance_labels, true_bag_labels):
        """Best-matching candidate operator + learned softmax weights."""
        batch_size = instance_labels.size(0)
        scores = {op: 0 for op in self.candidate_operators}
        for i in range(batch_size):
            y1 = instance_labels[i, 0].long()
            y2 = instance_labels[i, 1].long()
            true_label = true_bag_labels[i].item()
            for op_name in self.candidate_operators:
                pred = int(OPERATOR_FNS[op_name](y1, y2).item())
                if pred == true_label:
                    scores[op_name] += 1
        scores = {op: (v / batch_size if batch_size > 0 else 0.0) for op, v in scores.items()}
        best_operator = max(scores, key=scores.get)
        learned_weights = F.softmax(self.candidate_weights, dim=0)
        scores['learned_weights'] = {
            op: learned_weights[i].item()
            for i, op in enumerate(self.candidate_operators)
        }
        return best_operator, scores

    def get_operator_weights(self):
        """Get learned softmax weights keyed by operator name."""
        weights = F.softmax(self.candidate_weights, dim=0)
        return {op: weights[i].item() for i, op in enumerate(self.candidate_operators)}


# ============================================================================
# Neural CP Classifier
# ============================================================================

class CPClassifier(nn.Module):
    """
    Neural Classifier for CP predicate
    Classifies individual instances (MNIST digits)
    """
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10)  # 10 digit classes
        )
    
    def forward(self, x):
        """
        Args:
            x: Tensor [B, 1, 28, 28] - MNIST images
        
        Returns:
            probs: Tensor [B, 10] - Probability distribution over digits
        """
        logits = self.cnn(x)
        probs = F.softmax(logits, dim=1)
        return probs
    
    def predict(self, x):
        """Get most likely digit prediction"""
        probs = self.forward(x)
        return torch.argmax(probs, dim=1)


# ============================================================================
# Unified Learning Framework
# ============================================================================

class UnifiedMIPLLFramework(nn.Module):
    """
    Unified framework for learning TP and CP jointly with bidirectional reasoning
    
    Implements:
    - Iterative refinement between TP and CP
    - Bidirectional reasoning (TP↔CP↔OP)
    - Learnable operators (structure discovery)
    - Constraint-based learning
    """
    def __init__(
        self,
        max_label=18,
        cp_hidden_dim=128,
        tp_hidden_dim=64,
        use_learnable_tp=True,
        use_candidates=True,
        loss_weights=None,
        disable_cp=False,
        enable_cp_entropy_loss=True,
        enable_ilp_loss=True,
        cp_tp_distance='kl',
        candidate_operators=None,    # B (background knowledge): operator set for LearnableTP
        cp_confidence_mode='per_instance',  # 'per_instance' | 'bag_level' | 'both'
    ):
        super().__init__()
        
        # CP: Instance classifier
        self.cp_classifier = CPClassifier()
        
        # TP: Transition predicate (learnable or candidate-based)
        self.use_learnable_tp = use_learnable_tp
        if use_learnable_tp:
            self.tp = LearnableTP(max_label=max_label, hidden_dim=tp_hidden_dim,
                                  candidate_operators=candidate_operators)
        else:
            self.tp = None  # Will use candidate operators only
        
        self.use_candidates = use_candidates
        self.max_label = max_label
        self.loss_weights = loss_weights or {}
        self.disable_cp = disable_cp
        # Two granular toggles for loss terms beyond Algorithm 1:
        #   enable_cp_entropy_loss : anti-collapse entropy regulariser (code extension).
        #   enable_ilp_loss        : soft E+/E- objective (code extension).
        # Set both False to match Algorithm 1's four-term loss exactly.
        self.enable_cp_entropy_loss = enable_cp_entropy_loss
        self.enable_ilp_loss = enable_ilp_loss
        # cp_tp_distance: 'kl' (code default) or 'l2' (Algorithm 1 notation).
        self.cp_tp_distance = cp_tp_distance
        # cp_confidence_mode: which form of L_cp = CP_confidence(...) to use.
        # Algorithm 1 writes "CP_confidence(ŝ_CP)" but the semantic intent is
        # "encourage CP commitment", which admits multiple operationalisations.
        #   'per_instance' : -mean(max(cp1)) - mean(max(cp2))
        #                    Strong anti-uniform signal at per-digit level.
        #                    One-hot per-instance ⇒ one-hot bag (strictly stronger).
        #                    Default — empirically stabilises add/multiply training.
        #   'bag_level'    : -mean(max(tp_bag_probs))
        #                    Literal reading of CP_confidence(ŝ_CP).
        #                    Strictly weaker; satisfied by collapse just as much
        #                    as by correct prediction.
        #   'both'         : sum of the two.
        if cp_confidence_mode not in ('per_instance', 'bag_level', 'both'):
            raise ValueError(f'cp_confidence_mode must be per_instance|bag_level|both, '
                             f'got {cp_confidence_mode!r}')
        self.cp_confidence_mode = cp_confidence_mode

        # Baseline bag classifier (no TP semantics)
        self.baseline_bag = nn.Sequential(
            nn.Linear(20, 128),
            nn.ReLU(),
            nn.Linear(128, max_label + 1),
        )
        
        # Weights for combining different sources of information
        self.op_weight = nn.Parameter(torch.tensor(0.3))  # Weight for weak supervision (OP)
        self.cp_weight = nn.Parameter(torch.tensor(0.4))  # Weight for instance classification (CP)
        self.tp_weight = nn.Parameter(torch.tensor(0.3))  # Weight for transition (TP)
        
        # Temperature for soft reasoning
        self.temperature = 0.1

        # CP-refinement blend weights (used by _refine_cp_from_bag and
        # _cp_inference_reasoning).  Defaults preserve previous magic constants;
        # exposed here so experiments can tune / ablate.
        # contribution_boost: multiplier on bag-derived support per digit value.
        # op_guidance_weight: weight of OP-derived guidance in CP refinement.
        # unknown_op_cp_blend: weight of original CP in unknown-σ refinement.
        self.contribution_boost = 0.2
        self.op_guidance_weight = 0.2
        self.unknown_op_cp_blend = 0.5
    
    def forward(self, images, candidate_labels=None, mode='unified', fixed_operator=None):
        """
        Unified forward pass with bidirectional reasoning
        
        Args:
            images: Tuple of (img1_batch, img2_batch), each [B, 1, 28, 28]
            candidate_labels: List of candidate label sets for each bag
            mode: 'unified' (iterative), 'tp_inference' (Scenario 1), 'cp_inference' (Scenario 2)
            fixed_operator: Optional operator ('add', 'multiply', 'xor') for CP refinement
        
        Returns:
            dict with predictions and intermediate values
        """
        # Store mode for loss computation
        self._current_mode = mode
        
        img1, img2 = images
        batch_size = img1.size(0)
        
        # CP: Get instance-level predictions
        if self.disable_cp:
            cp1_probs = torch.full((batch_size, 10), 0.1, device=img1.device)
            cp2_probs = torch.full((batch_size, 10), 0.1, device=img2.device)
        else:
            cp1_probs = self.cp_classifier(img1)  # [B, 10]
            cp2_probs = self.cp_classifier(img2)  # [B, 10]
        
        cp1_pred = torch.argmax(cp1_probs, dim=1)  # [B]
        cp2_pred = torch.argmax(cp2_probs, dim=1)  # [B]
        
        instance_labels = torch.stack([cp1_pred, cp2_pred], dim=1)  # [B, 2]
        
        # TP: Get bag-level predictions from transition
        if self.use_learnable_tp:
            tp_bag_probs = self.tp(instance_labels, mode='learned')  # [B, max_label+1]
        elif fixed_operator is not None:
            # Use the known operator directly when provided
            # Uses soft CP probabilities for differentiable computation
            tp_bag_probs = self._compute_known_operator_tp_soft(cp1_probs, cp2_probs, fixed_operator)  # [B, max_label+1]
        else:
            # Use candidate operators (for structure discovery when operator is unknown)
            tp_bag_probs = self._compute_candidate_tp(instance_labels)  # [B, max_label+1]
        
        # OP: Get weak supervision probabilities
        if candidate_labels is not None:
            op_probs = self._create_op_probs(candidate_labels, batch_size)  # [B, max_label+1]
        else:
            op_probs = torch.zeros(batch_size, self.max_label + 1, device=img1.device)
        
        # Unified reasoning: iterative refinement
        if mode == 'baseline_op':
            baseline_logits = self.baseline_bag(torch.cat([cp1_probs, cp2_probs], dim=1))
            final_probs = F.softmax(baseline_logits, dim=1)
        elif mode == 'unified':
            final_probs = self._unified_reasoning(
                cp1_probs, cp2_probs, tp_bag_probs, op_probs, instance_labels, fixed_operator=fixed_operator
            )
        elif mode == 'tp_inference':
            # Scenario 1: Infer TP from CP and OP
            final_probs = self._tp_inference_reasoning(cp1_probs, cp2_probs, op_probs, instance_labels)
        elif mode == 'cp_inference':
            # Scenario 2: Infer CP from TP and OP
            # This mode refines CP predictions, so we need to get the refined CP
            final_probs, refined_cp1, refined_cp2 = self._cp_inference_reasoning(
                cp1_probs, cp2_probs, tp_bag_probs, op_probs, fixed_operator
            )
            # Return refined CP so gradients flow back to CP classifier
            return {
                'bag_probs': final_probs,
                'cp1_probs': refined_cp1,  # Refined CP - gradients flow back!
                'cp2_probs': refined_cp2,  # Refined CP - gradients flow back!
                'tp_bag_probs': tp_bag_probs,
                'op_probs': op_probs,
                'instance_labels': instance_labels,
            }
        else:
            final_probs = tp_bag_probs
        
        return {
            'bag_probs': final_probs,
            'cp1_probs': cp1_probs,
            'cp2_probs': cp2_probs,
            'tp_bag_probs': tp_bag_probs,
            'op_probs': op_probs,
            'instance_labels': instance_labels,
        }
    
    def _compute_known_operator_tp_soft(self, cp1_probs, cp2_probs, operator):
        """Soft outer-product TP under a KNOWN operator σ. Fully differentiable in CP.

        bag_probs[s] = Σ_{i,j : σ(i,j)=s} cp1[i] * cp2[j].
        Supports any operator in OPERATOR_FNS (add, multiply, xor, max, min, ...).
        """
        batch_size = cp1_probs.size(0)
        bag_probs = torch.zeros(batch_size, self.max_label + 1, device=cp1_probs.device)

        if operator not in OPERATOR_FNS:
            raise ValueError(f'Unknown operator {operator!r}; '
                             f'available: {list(OPERATOR_FNS)}')

        # Plain python op (i, j are scalars), so torch.maximum/minimum aren't needed.
        def _scalar_op(i, j):
            if operator == 'add':      return i + j
            if operator == 'multiply': return i * j
            if operator == 'xor':      return i ^ j
            if operator == 'max':      return max(i, j)
            if operator == 'min':      return min(i, j)
            raise ValueError(operator)

        for i in range(10):
            for j in range(10):
                s = min(_scalar_op(i, j), self.max_label)
                bag_probs[:, s] += cp1_probs[:, i] * cp2_probs[:, j]

        bag_probs = bag_probs / (bag_probs.sum(dim=1, keepdim=True) + 1e-10)
        return bag_probs
    
    def _compute_candidate_tp(self, instance_labels, candidate_operators=None):
        """Marginalise TP over a uniform prior on the supplied candidate set.

        FALLBACK ONLY. Used when use_learnable_tp=False and no fixed_operator is
        supplied. Each candidate σ casts one vote for its predicted bag label;
        result is normalised. Not operator *selection* — uniform uncertainty.

        Args:
            candidate_operators: list of operator names from OPERATOR_FNS.
                Defaults to ['add','multiply','xor'] for back-compatibility.
        """
        if candidate_operators is None:
            candidate_operators = ['add', 'multiply', 'xor']
        for op in candidate_operators:
            if op not in OPERATOR_FNS:
                raise ValueError(f'Unknown operator {op!r}')

        batch_size = instance_labels.size(0)
        bag_probs = torch.zeros(batch_size, self.max_label + 1,
                                device=instance_labels.device)
        for b in range(batch_size):
            y1 = int(instance_labels[b, 0].item())
            y2 = int(instance_labels[b, 1].item())
            for op_name in candidate_operators:
                pred = OPERATOR_FNS[op_name](
                    torch.tensor(y1), torch.tensor(y2)).item()
                if 0 <= pred <= self.max_label:
                    bag_probs[b, int(pred)] += 1.0

        bag_probs = bag_probs / (bag_probs.sum(dim=1, keepdim=True) + 1e-10)
        return bag_probs
    
    def _create_op_probs(self, candidate_labels, batch_size):
        """Create OP probability distribution from candidate labels.

        OP(x, s) is 1/|candidates| for each s in the candidate set and 0 otherwise.
        This is the soft approximation of the Observed Predicate.
        """
        op_probs = torch.zeros(batch_size, self.max_label + 1, device=next(self.parameters()).device)

        for i, candidates in enumerate(candidate_labels):
            if candidates is None:
                continue
            if torch.is_tensor(candidates):
                candidates = candidates.tolist()
            if isinstance(candidates, (list, tuple)) and len(candidates) > 0:
                prob = 1.0 / len(candidates)
                for label in candidates:
                    if 0 <= label <= self.max_label:
                        op_probs[i, label] = prob

        return op_probs
    
    def _unified_reasoning(self, cp1_probs, cp2_probs, tp_probs, op_probs, instance_labels, fixed_operator=None, num_iterations=3):
        """
        Unified bidirectional reasoning: iteratively refine TP and CP
        
        IMPROVED: Now actually refines CP predictions based on bag predictions!
        """
        # Start with TP predictions and CP probabilities
        current_probs = tp_probs.clone()
        current_cp1 = cp1_probs.clone()
        current_cp2 = cp2_probs.clone()
        
        for iteration in range(num_iterations):
            # Step 1: Refine CP based on bag predictions (NEW! True bidirectional refinement)
            if fixed_operator:
                current_cp1 = self._refine_cp_from_bag(current_cp1, current_probs, op_probs, fixed_operator, instance_idx=0)
                current_cp2 = self._refine_cp_from_bag(current_cp2, current_probs, op_probs, fixed_operator, instance_idx=1)
            
            # Step 2: Recompute TP from refined CP.
            # All paths use soft CP so gradients flow back to the CP classifier
            # (mirrors the marginalisation used in compute_eplus_eminus_loss).
            if fixed_operator is not None:
                refined_tp = self._compute_known_operator_tp_soft(current_cp1, current_cp2, fixed_operator)
            elif self.use_learnable_tp:
                # Soft marginalisation over the learned candidate set. Keeps CP
                # *and* candidate_weights differentiable here; Gumbel hard runs
                # in LearnableTP.forward for the selection path.
                op_w = F.softmax(self.tp.candidate_weights, dim=0)
                refined_tp = sum(
                    op_w[k] * self._compute_known_operator_tp_soft(current_cp1, current_cp2, op_name)
                    for k, op_name in enumerate(self.tp.candidate_operators)
                )
            else:
                # Uniform prior over the default 3-op set on soft CP.
                default_ops = ['add', 'multiply', 'xor']
                refined_tp = sum(
                    self._compute_known_operator_tp_soft(current_cp1, current_cp2, op_name)
                    for op_name in default_ops
                ) / float(len(default_ops))
            
            # Step 3: Refine bag predictions using OP (weak supervision).
            # The previous version had an additional Step 4 that combined
            # `current_probs` with `cp_confidence * current_probs` and then
            # renormalised; algebraically this is a scalar reweighting of the
            # same distribution and reduces to `current_probs` after
            # renormalisation, so Step 4 was a no-op and has been removed.
            current_probs = self._soft_weighted_combine(
                refined_tp, op_probs, self.op_weight
            )
            # Normalize
            current_probs = current_probs / (current_probs.sum(dim=1, keepdim=True) + 1e-10)
        
        return current_probs
    
    def _refine_cp_from_bag(self, cp_probs, bag_probs, op_probs, fixed_operator, instance_idx):
        """
        Refine CP predictions based on bag predictions and TP constraints
        
        Idea: If bag prediction is high for label s, and we know operator,
        then CP predictions should favor digit values that contribute to s
        """
        batch_size = cp_probs.size(0)
        num_digits = cp_probs.size(1)  # 10 digits
        device = cp_probs.device
        
        # Start with original CP predictions
        refined_cp = cp_probs.clone()
        
        if fixed_operator == 'add':
            # For each digit value i, compute how likely it contributes to high-probability bag labels
            for i in range(num_digits):
                contribution = torch.zeros(batch_size, device=device)
                
                # For digit i, what bag labels would it contribute to with the other instance?
                # We need to consider all possible values for the other instance (0-9)
                for j in range(num_digits):
                    s = min(i + j, bag_probs.size(1) - 1)
                    # Weight by bag probability and other instance's CP probability (if available)
                    # For simplicity, just use bag probability
                    contribution += bag_probs[:, s]
                
                # Refine CP probability for digit i based on contribution
                # Higher contribution -> higher probability
                contribution = contribution / num_digits  # Normalize
                refined_cp[:, i] = cp_probs[:, i] * (1.0 + self.contribution_boost * contribution)

        elif fixed_operator == 'multiply':
            for i in range(num_digits):
                contribution = torch.zeros(batch_size, device=device)
                for j in range(num_digits):
                    m = min(i * j, bag_probs.size(1) - 1)
                    contribution += bag_probs[:, m]
                contribution = contribution / num_digits
                refined_cp[:, i] = cp_probs[:, i] * (1.0 + self.contribution_boost * contribution)

        elif fixed_operator == 'xor':
            for i in range(num_digits):
                contribution = torch.zeros(batch_size, device=device)
                for j in range(num_digits):
                    x = min(i ^ j, bag_probs.size(1) - 1)
                    contribution += bag_probs[:, x]
                contribution = contribution / num_digits
                refined_cp[:, i] = cp_probs[:, i] * (1.0 + self.contribution_boost * contribution)
        
        # Also incorporate OP guidance - if OP suggests certain bag labels, prefer CP values that lead to them
        if op_probs is not None:
            op_guidance = torch.zeros(batch_size, num_digits, device=device)
            for i in range(num_digits):
                for j in range(num_digits):
                    if fixed_operator == 'add':
                        s = min(i + j, op_probs.size(1) - 1)
                    elif fixed_operator == 'multiply':
                        s = min(i * j, op_probs.size(1) - 1)
                    elif fixed_operator == 'xor':
                        s = min(i ^ j, op_probs.size(1) - 1)
                    else:
                        continue
                    op_guidance[:, i] += op_probs[:, s] / num_digits
            
            refined_cp = (1.0 - self.op_guidance_weight) * refined_cp + self.op_guidance_weight * op_guidance
        
        # Normalize
        refined_cp = refined_cp / (refined_cp.sum(dim=1, keepdim=True) + 1e-10)
        
        return refined_cp
    
    def _tp_inference_reasoning(self, cp1_probs, cp2_probs, op_probs, instance_labels):
        """Scenario 1: Infer TP from CP and OP"""
        # Start with TP computed from CP (not OP - that would be cheating!)
        # Get CP predictions
        cp1_pred = torch.argmax(cp1_probs, dim=1)
        cp2_pred = torch.argmax(cp2_probs, dim=1)
        instance_preds = torch.stack([cp1_pred, cp2_pred], dim=1)
        
        # Compute TP from CP
        if self.use_learnable_tp:
            tp_probs = self.tp(instance_preds, mode='learned')
        else:
            tp_probs = self._compute_candidate_tp(instance_preds)
        
        # Start with TP, then refine with OP (weak supervision should guide, not dominate)
        current_probs = tp_probs.clone()
        
        # Combine TP and OP (OP should be a guide, not the main signal)
        # Use lower weight for OP to avoid cheating
        op_weight = torch.clamp(self.op_weight, 0.0, 0.3)  # Cap OP weight at 30%
        final_probs = self._soft_weighted_combine(
            current_probs, op_probs, op_weight
        )
        
        # CRITICAL: Normalize to ensure probabilities sum to 1.0 (prevents NaN in loss!)
        final_probs = final_probs / (final_probs.sum(dim=1, keepdim=True) + 1e-10)
        
        return final_probs
    
    def _cp_inference_reasoning(self, cp1_probs, cp2_probs, tp_probs, op_probs, fixed_operator=None):
        """
        Scenario 2: Infer CP from TP and OP
        
        Refines CP predictions based on TP and OP constraints.
        Uses backward reasoning: if bag label is s, what instance labels could produce it?
        """
        # Step 1: Combine TP and OP to get target bag probabilities
        # Start with TP (known transition from current CP)
        bag_probs_from_tp = tp_probs.clone()
        
        # Refine using OP (weak supervision)
        bag_probs = self._soft_weighted_combine(
            bag_probs_from_tp, op_probs, self.op_weight
        )
        bag_probs = bag_probs / (bag_probs.sum(dim=1, keepdim=True) + 1e-10)
        
        # Step 2: Refine CP predictions based on bag probabilities (backward reasoning)
        # If we know the operator, we can infer which instance labels are likely given bag labels
        if fixed_operator is not None:
            # Use the existing refinement method that knows the operator
            refined_cp1 = self._refine_cp_from_bag(cp1_probs, bag_probs, op_probs, fixed_operator, instance_idx=0)
            refined_cp2 = self._refine_cp_from_bag(cp2_probs, bag_probs, op_probs, fixed_operator, instance_idx=1)
        else:
            # Unknown σ: blend original CP with a uniform-prior refinement over all
            # candidate operators.  Not as sharp as a learned/fixed σ, but better
            # than no refinement.  (See _compute_candidate_tp for the same prior
            # used in TP marginalisation.)
            candidate_ops = ['add', 'multiply', 'xor']
            num_ops = float(len(candidate_ops))

            op_refined_cp1 = torch.zeros_like(cp1_probs)
            op_refined_cp2 = torch.zeros_like(cp2_probs)
            for op in candidate_ops:
                op_refined_cp1 += self._refine_cp_from_bag(
                    cp1_probs, bag_probs, op_probs, op, instance_idx=0
                ) / num_ops
                op_refined_cp2 += self._refine_cp_from_bag(
                    cp2_probs, bag_probs, op_probs, op, instance_idx=1
                ) / num_ops

            # Blend with the original CP using `unknown_op_cp_blend`
            # (default 0.5/0.5 — replaces the old magic 0.33 prior mixture).
            w = self.unknown_op_cp_blend
            refined_cp1 = w * cp1_probs + (1.0 - w) * op_refined_cp1
            refined_cp2 = w * cp2_probs + (1.0 - w) * op_refined_cp2

            # Defensive renormalisation — both inputs are already distributions,
            # so this is a no-op except for floating-point drift.
            refined_cp1 = refined_cp1 / (refined_cp1.sum(dim=1, keepdim=True) + 1e-10)
            refined_cp2 = refined_cp2 / (refined_cp2.sum(dim=1, keepdim=True) + 1e-10)
        
        # Step 3: Recompute bag probabilities from refined CP
        # Get refined instance predictions
        refined_cp1_pred = torch.argmax(refined_cp1, dim=1)
        refined_cp2_pred = torch.argmax(refined_cp2, dim=1)
        refined_instances = torch.stack([refined_cp1_pred, refined_cp2_pred], dim=1)
        
        # Recompute TP from refined CP
        # Use the known operator directly when available
        if fixed_operator is not None:
            refined_tp = self._compute_known_operator_tp_soft(refined_cp1, refined_cp2, fixed_operator)
        else:
            refined_tp = self._compute_candidate_tp(refined_instances)
        
        # Combine with OP
        final_probs = self._soft_weighted_combine(
            refined_tp, op_probs, self.op_weight
        )
        
        # CRITICAL: Normalize to ensure probabilities sum to 1.0 (prevents NaN in loss!)
        final_probs = final_probs / (final_probs.sum(dim=1, keepdim=True) + 1e-10)
        
        # Return refined CP so gradients can flow back to CP classifier
        return final_probs, refined_cp1, refined_cp2
    
    def _soft_weighted_combine(self, probs1, probs2, weight):
        """Soft weighted combination of two probability distributions"""
        # Keep weights in [0, 1] so the mixture stays a valid probability distribution.
        weight = torch.clamp(weight, 0.0, 1.0)
        return (1 - weight) * probs1 + weight * probs2
    
    def compute_eplus_eminus_loss(self, cp1_probs, cp2_probs, candidate_labels, fixed_operator=None):
        """
        Soft proxy for the ILP objective max_H (|E⁺| − |E⁻|).

        Per-bag definitions on the soft TP distribution P_σ(s | x):
            E⁺(bag) = Σ_{s ∈ candidates}  P_σ(s | x)   ∈ [0, 1]
            E⁻(bag) = 1 − E⁺(bag)                       ∈ [0, 1]

        Because E⁻ := 1 − E⁺ by construction, minimising (E⁻ − E⁺) is
        mathematically equivalent to maximising E⁺.  We retain the |E⁺| − |E⁻|
        framing; hard discrete E⁺/E⁻ counting for diagnostic
        purposes lives offline in run_eplus_eminus_tracking.py.

        Operator handling — all paths keep CP fully differentiable:
          * fixed σ        → soft TP via outer-product marginalisation over CP.
          * learnable σ    → marginalise CP *and* the operator
                             (softmax(candidate_weights) as op prior).
                             Gradients reach CP *and* the op weights.
                             LearnableTP.forward (Gumbel hard-select) is still
                             used for the forward bag-label prediction path;
                             here we use the fully-soft marginalisation only
                             to drive joint optimisation of CP and σ.
          * no σ           → uniform-operator prior (matches _compute_candidate_tp
                             but on soft CP, so gradients flow back to CP).
        """
        batch_size = cp1_probs.size(0)
        device = cp1_probs.device

        if fixed_operator is not None:
            tp_dist = self._compute_known_operator_tp_soft(cp1_probs, cp2_probs, fixed_operator)
        elif self.use_learnable_tp:
            # Soft marginalisation over the learned candidate set; |B| = K.
            op_w = F.softmax(self.tp.candidate_weights, dim=0)
            tp_dist = sum(
                op_w[k] * self._compute_known_operator_tp_soft(cp1_probs, cp2_probs, op_name)
                for k, op_name in enumerate(self.tp.candidate_operators)
            )
        else:
            default_ops = ['add', 'multiply', 'xor']
            tp_dist = sum(
                self._compute_known_operator_tp_soft(cp1_probs, cp2_probs, op_name)
                for op_name in default_ops
            ) / float(len(default_ops))

        # E⁺ score per bag = TP probability mass on candidate labels.
        eplus_scores = torch.zeros(batch_size, device=device)
        valid_mask = torch.zeros(batch_size, device=device, dtype=torch.bool)
        for i, candidates in enumerate(candidate_labels):
            if candidates is None or len(candidates) == 0:
                continue  # No supervision → bag is excluded from the loss.
            if torch.is_tensor(candidates):
                candidates = candidates.tolist()
            valid = [c for c in candidates if 0 <= c <= self.max_label]
            if not valid:
                continue
            eplus_scores[i] = sum(tp_dist[i, c] for c in valid)
            valid_mask[i] = True

        if valid_mask.sum() == 0:
            # No supervised bags in this batch — return 0 connected to the graph
            # (so .backward() still works) without contributing any signal.
            return tp_dist.sum() * 0.0

        eminus_scores = 1.0 - eplus_scores
        ilp_loss = (eminus_scores - eplus_scores)[valid_mask].mean()
        return ilp_loss

    def compute_unified_loss(self, predictions, true_labels, candidate_labels, constraints, fixed_operator=None):
        """Six-term loss (Algorithm 1's four + two code extensions):

          1. ce_loss              CE(ŝ, s)                     # L_bag
          2. constraint_loss      constraint(ŝ_TP, s)          # L_con
          3. cp_confidence_loss   -max(ŝ_CP)                   # L_cp on bag-level
          4. cp_tp_consistency    KL or ||ŝ - ŝ_CP||           # L_ctp
          5. cp_entropy_loss      -H[CP]                       # code extension (anti-collapse)
          6. ilp_loss             1 - E^+ (soft)               # code extension (ILP objective proxy)

        ŝ_CP = predictions['tp_bag_probs'] = soft TP(CP) — the CP-derived bag prediction.
        cp_entropy_loss and ilp_loss can be disabled via the model's
        enable_cp_entropy_loss / enable_ilp_loss flags (both False = Algorithm 1).
        """
        bag_probs    = predictions['bag_probs']
        cp1_probs    = predictions['cp1_probs']
        cp2_probs    = predictions['cp2_probs']
        tp_bag_probs = predictions['tp_bag_probs']        # ŝ_CP
        instance_labels = predictions['instance_labels']

        # 1. Classification loss (bag-level)
        # bag_probs is already a normalised distribution → use NLL on log-probs.
        # (Old code used F.cross_entropy(log(p)) which adds an implicit log_softmax
        # pass; mathematically identical forward, slightly different gradient.)
        ce_loss = F.nll_loss(torch.log(bag_probs + 1e-10), true_labels)

        # 2. Constraint loss: TP(CP(x1), CP(x2)) should match true label
        constraint_loss = self._compute_constraint_loss(
            instance_labels, true_labels, fixed_operator, cp1_probs, cp2_probs
        )

        # 3. CP_confidence(...) — Algorithm 1, line 553.
        # Paper writes "CP_confidence(ŝ_CP)" where ŝ_CP is the CP-derived bag
        # prediction. The semantic intent is "encourage CP commitment"; both
        # per-instance and bag-level operationalisations realise this intent.
        # Per-instance is strictly stronger (one-hot per-instance forces
        # one-hot bag, but not vice versa) and empirically stabilises add /
        # multiply Scenario-2 training — the bag-level form alone allows the
        # constant-prediction collapse to satisfy the regulariser trivially.
        per_inst = -torch.mean(torch.max(cp1_probs, dim=1)[0]) \
                   - torch.mean(torch.max(cp2_probs, dim=1)[0])
        bag_lvl  = -torch.mean(torch.max(tp_bag_probs, dim=1)[0])
        if self.cp_confidence_mode == 'per_instance':
            cp_confidence_loss = per_inst
        elif self.cp_confidence_mode == 'bag_level':
            cp_confidence_loss = bag_lvl
        else:  # 'both'
            cp_confidence_loss = per_inst + bag_lvl

        # 3b. CP entropy regularisation — penalise degenerate collapse
        # (e.g. always predicting d1=d2=0 which trivially satisfies XOR=0).
        # Maximising entropy discourages sharp-but-wrong constant predictions.
        cp_entropy_loss = (
            torch.sum(cp1_probs * torch.log(cp1_probs + 1e-10), dim=1).mean()
            + torch.sum(cp2_probs * torch.log(cp2_probs + 1e-10), dim=1).mean()
        )  # negative entropy; minimising this maximises entropy → avoids collapse

        # 4. CP-TP consistency loss
        cp_tp_consistency_loss = self._compute_cp_tp_consistency_loss(
            cp1_probs, cp2_probs, bag_probs, fixed_operator
        )

        # 5. ILP E+/E- loss — the theoretical ILP objective
        ilp_loss = self.compute_eplus_eminus_loss(
            cp1_probs, cp2_probs, candidate_labels, fixed_operator
        )

        # Weights
        base_constraint_weight = self.loss_weights.get('constraint', 1.0)
        cp_tp_weight = self.loss_weights.get('cp_tp', 0.5)
        cp_conf_weight = self.loss_weights.get('cp_confidence', 0.05)
        cp_entropy_weight = self.loss_weights.get('cp_entropy', 0.1)
        ilp_weight = self.loss_weights.get('ilp', 0.5)
        # Granular gating: zero either code-extra term independently. Setting both
        # to False reproduces Algorithm 1's four-term loss exactly.
        if not self.enable_cp_entropy_loss:
            cp_entropy_weight = 0.0
        if not self.enable_ilp_loss:
            ilp_weight = 0.0
        # Use the constraint weight verbatim from loss_weights (PAPER_WEIGHTS sets
        # it to 1.0). The previous code silently scaled by 0.3 in
        # `mode='cp_inference'`, which made the effective lambda_con
        # differ from the value in Algorithm 1. The
        # scaling is removed for honesty; the experiments
        # use `mode='unified'` and were never affected.
        constraint_weight = base_constraint_weight

        total_loss = (
            ce_loss
            + constraint_weight * constraint_loss
            + cp_tp_weight * cp_tp_consistency_loss
            + cp_conf_weight * cp_confidence_loss
            + cp_entropy_weight * cp_entropy_loss
            + ilp_weight * ilp_loss
        )

        return {
            'total_loss': total_loss,
            'ce_loss': ce_loss,
            'constraint_loss': constraint_loss,
            'cp_tp_consistency_loss': cp_tp_consistency_loss,
            'cp_confidence_loss': cp_confidence_loss,
            'cp_entropy_loss': cp_entropy_loss,
            'ilp_loss': ilp_loss,
        }
    
    def _compute_cp_tp_consistency_loss(self, cp1_probs, cp2_probs, bag_probs, fixed_operator):
        """
        Encourage CP predictions that are consistent with bag predictions via TP
        
        NEW: This loss encourages CP to align with TP constraints
        """
        batch_size = cp1_probs.size(0)
        num_classes = bag_probs.size(1)
        device = cp1_probs.device
        
        # Compute expected bag probabilities from CP using soft TP
        expected_bag_probs = torch.zeros(batch_size, num_classes, device=device)
        
        if fixed_operator == 'add':
            for i in range(10):
                for j in range(10):
                    s = min(i + j, num_classes - 1)
                    expected_bag_probs[:, s] += cp1_probs[:, i] * cp2_probs[:, j]
        elif fixed_operator == 'multiply':
            for i in range(10):
                for j in range(10):
                    m = min(i * j, num_classes - 1)
                    expected_bag_probs[:, m] += cp1_probs[:, i] * cp2_probs[:, j]
        elif fixed_operator == 'xor':
            for i in range(10):
                for j in range(10):
                    x = min(i ^ j, num_classes - 1)
                    expected_bag_probs[:, x] += cp1_probs[:, i] * cp2_probs[:, j]
        else:
            # No fixed operator - skip this loss
            return torch.tensor(0.0, device=device)
        
        # Normalize
        expected_bag_probs = expected_bag_probs / (expected_bag_probs.sum(dim=1, keepdim=True) + 1e-10)
        
        # Algorithm 1 uses L2: L_ctp = ||ŝ_CP - ŝ_TP||.
        # Code default is KL(bag_probs || expected_bag_probs) which is smoother
        # but quantitatively different. Toggle via self.cp_tp_distance.
        if self.cp_tp_distance == 'l2':
            # MSE per bag, mean over batch — matches L2 norm framing.
            consistency_loss = F.mse_loss(bag_probs, expected_bag_probs)
        else:
            consistency_loss = F.kl_div(
                torch.log(expected_bag_probs + 1e-10),
                bag_probs,
                reduction='batchmean'
            )

        return consistency_loss
    
    def _compute_constraint_loss(self, instance_labels, true_labels, fixed_operator, cp1_probs, cp2_probs):
        """
        Compute differentiable constraint loss: TP(CP(x1), CP(x2)) should equal true label
        
        Uses soft probabilities instead of hard labels to maintain differentiability
        """
        batch_size = instance_labels.size(0)
        device = instance_labels.device

        # Convert true_labels to one-hot for differentiable loss. The
        # number of classes is the same `max_label + 1` used by
        # bag_probs in forward() so that the constraint loss and the
        # bag-CE loss live in the same probability space. Using
        # `true_labels.max() + 1` would clip multiply pairs producing
        # bag labels above the batch max into the wrong bin.
        num_classes = self.max_label + 1
        true_one_hot = F.one_hot(true_labels, num_classes=num_classes).float()  # [B, num_classes]
        
        if fixed_operator == 'add':
            # Soft addition: compute expected sum from CP probabilities
            # For each possible pair (i, j), probability is cp1_probs[:, i] * cp2_probs[:, j]
            # Sum would be i + j
            expected_sum = torch.zeros(batch_size, device=device)
            for i in range(10):
                for j in range(10):
                    pair_prob = cp1_probs[:, i] * cp2_probs[:, j]
                    expected_sum += pair_prob * (i + j)
            
            # Convert to probability distribution over possible sums (0-18)
            computed_probs = torch.zeros(batch_size, num_classes, device=device)
            for i in range(10):
                for j in range(10):
                    s = min(i + j, num_classes - 1)
                    computed_probs[:, s] += cp1_probs[:, i] * cp2_probs[:, j]
            
            # Normalize to ensure probabilities sum to 1.0
            computed_probs = computed_probs / (computed_probs.sum(dim=1, keepdim=True) + 1e-10)

            # NLL on log-probs (computed_probs is already a distribution)
            constraint_loss = F.nll_loss(torch.log(computed_probs + 1e-10), true_labels)

        elif fixed_operator == 'multiply':
            # Soft multiplication
            computed_probs = torch.zeros(batch_size, num_classes, device=device)
            for i in range(10):
                for j in range(10):
                    m = min(i * j, num_classes - 1)
                    computed_probs[:, m] += cp1_probs[:, i] * cp2_probs[:, j]
            # Normalize to ensure probabilities sum to 1.0
            computed_probs = computed_probs / (computed_probs.sum(dim=1, keepdim=True) + 1e-10)
            # NLL on log-probs (computed_probs is already a distribution)
            constraint_loss = F.nll_loss(torch.log(computed_probs + 1e-10), true_labels)

        elif fixed_operator == 'xor':
            # Soft XOR
            computed_probs = torch.zeros(batch_size, num_classes, device=device)
            for i in range(10):
                for j in range(10):
                    x = min(i ^ j, num_classes - 1)
                    computed_probs[:, x] += cp1_probs[:, i] * cp2_probs[:, j]
            # Normalize to ensure probabilities sum to 1.0
            computed_probs = computed_probs / (computed_probs.sum(dim=1, keepdim=True) + 1e-10)
            # NLL on log-probs (computed_probs is already a distribution)
            constraint_loss = F.nll_loss(torch.log(computed_probs + 1e-10), true_labels)

        else:
            # Use learned TP - already differentiable
            if self.use_learnable_tp:
                tp_probs = self.tp(instance_labels, mode='learned')
                # Ensure probabilities are normalized
                tp_probs = tp_probs / (tp_probs.sum(dim=1, keepdim=True) + 1e-10)
                # NLL on log-probs (tp_probs is already a distribution)
                constraint_loss = F.nll_loss(torch.log(tp_probs + 1e-10), true_labels)
            else:
                # Default to soft addition
                computed_probs = torch.zeros(batch_size, num_classes, device=device)
                for i in range(10):
                    for j in range(10):
                        s = min(i + j, num_classes - 1)
                        computed_probs[:, s] += cp1_probs[:, i] * cp2_probs[:, j]
                # Normalize to ensure probabilities sum to 1.0
                computed_probs = computed_probs / (computed_probs.sum(dim=1, keepdim=True) + 1e-10)
                # NLL on log-probs (computed_probs is already a distribution)
                constraint_loss = F.nll_loss(torch.log(computed_probs + 1e-10), true_labels)

        return constraint_loss


# ============================================================================
# Enhanced Evaluation with Statistical Validation
# ============================================================================

def comprehensive_evaluation(model, predictions, true_labels, true_instance_labels, 
                            candidate_labels, constraints, fixed_operator=None):
    """
    Evaluate all metrics
    """
    bag_probs = predictions['bag_probs']
    instance_labels = predictions['instance_labels']
    
    # Convert true_instance_labels to tensor if it's a list/tuple
    if isinstance(true_instance_labels, (list, tuple)):
        if len(true_instance_labels) == 0:
            true_instance_labels = torch.zeros_like(instance_labels)
        elif torch.is_tensor(true_instance_labels[0]):
            true_instance_labels = torch.stack(true_instance_labels)
        else:
            true_instance_labels = torch.tensor(true_instance_labels)

    # If stacked as [2, B], transpose to [B, 2]
    if torch.is_tensor(true_instance_labels) and true_instance_labels.dim() == 2:
        if true_instance_labels.size(0) != instance_labels.size(0) and true_instance_labels.size(1) == instance_labels.size(0):
            true_instance_labels = true_instance_labels.transpose(0, 1).contiguous()
    if true_instance_labels.device != instance_labels.device:
        true_instance_labels = true_instance_labels.to(instance_labels.device)
    
    # Bag-level accuracy
    bag_pred = torch.argmax(bag_probs, dim=1)
    bag_accuracy = (bag_pred == true_labels).float().mean().item()
    
    # Instance-level accuracy (skip if shapes don't align)
    instance1_accuracy = None
    instance2_accuracy = None
    instance_accuracy = None
    if torch.is_tensor(true_instance_labels) and true_instance_labels.shape == instance_labels.shape:
        instance1_accuracy = (instance_labels[:, 0] == true_instance_labels[:, 0]).float().mean().item()
        instance2_accuracy = (instance_labels[:, 1] == true_instance_labels[:, 1]).float().mean().item()
        instance_accuracy = (instance1_accuracy + instance2_accuracy) / 2
    
    # Constraint satisfaction
    if fixed_operator:
        constraint_satisfied = 0
        for i in range(len(instance_labels)):
            y1, y2 = instance_labels[i, 0].item(), instance_labels[i, 1].item()
            target = true_labels[i].item()
            
            if fixed_operator == 'add':
                computed = y1 + y2
            elif fixed_operator == 'multiply':
                computed = y1 * y2
            elif fixed_operator == 'xor':
                computed = y1 ^ y2
            else:
                computed = 0
            
            if computed == target:
                constraint_satisfied += 1
        
        constraint_rate = constraint_satisfied / len(instance_labels) if instance_labels.size(0) > 0 else 0.0
    else:
        constraint_rate = None
    
    # CP confidence
    cp1_probs = predictions['cp1_probs']
    cp2_probs = predictions['cp2_probs']
    cp1_confidence = torch.max(cp1_probs, dim=1)[0].mean().item()
    cp2_confidence = torch.max(cp2_probs, dim=1)[0].mean().item()
    avg_cp_confidence = (cp1_confidence + cp2_confidence) / 2
    
    # Operator prediction (if using learnable TP)
    if model.use_learnable_tp:
        operator_pred, operator_scores = model.tp.predict_operator(instance_labels, true_labels)
    else:
        operator_pred = None
        operator_scores = None
    
    # Diagnostic gap metrics: expose spurious bag-level success without
    # semantic consistency (Bag-Constraint) or instance-level alignment (Bag-Inst).
    bag_minus_constraint = (bag_accuracy - constraint_rate) if constraint_rate is not None else None
    bag_minus_inst       = (bag_accuracy - instance_accuracy) if instance_accuracy is not None else None

    metrics = {
        'bag_level_accuracy':           bag_accuracy,
        'instance_level_accuracy':      instance_accuracy,
        'instance1_accuracy':           instance1_accuracy,
        'instance2_accuracy':           instance2_accuracy,
        'constraint_satisfaction_rate': constraint_rate,
        'bag_minus_constraint':         bag_minus_constraint,
        'bag_minus_inst':               bag_minus_inst,
        'cp_confidence':                avg_cp_confidence,
        'operator_prediction':          operator_pred,
        'operator_scores':              operator_scores,
    }

    return metrics


# ============================================================================
# Unified Training with Iterative Refinement
# ============================================================================

def train_unified_framework(
    model,
    train_loader,
    val_loader,
    test_loader,
    args,
    device,
    true_operator=None,
    mode='unified',
):
    """
    Train unified framework with iterative refinement
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5)
    
    best_val_acc = 0.0
    train_history = []
    val_history = []
    
    print("\n" + "="*80)
    print("Training Unified Framework")
    print("="*80)
    print(f"Mode: Unified (iterative TP↔CP refinement)")
    print(f"Learnable TP: {model.use_learnable_tp}")
    print(f"Device: {device}")
    print("="*80)
    
    for epoch in range(args.epochs):
        # Training phase
        model.train()
        train_losses = defaultdict(float)
        train_metrics = defaultdict(list)
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        
        for batch_idx, batch in enumerate(progress_bar):
            (img1, img2), true_labels, candidate_labels, instance_labels = batch
            
            img1 = img1.to(device)
            img2 = img2.to(device)
            true_labels = true_labels.to(device)
            
            # Forward pass with unified reasoning
            predictions = model((img1, img2), candidate_labels, mode=mode, fixed_operator=true_operator)
            
            # Compute loss
            loss_dict = model.compute_unified_loss(
                predictions, true_labels, candidate_labels, None, true_operator
            )
            
            total_loss = loss_dict['total_loss']
            
            # Backward pass
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            # Track metrics
            for key, value in loss_dict.items():
                if isinstance(value, torch.Tensor):
                    train_losses[key] += value.item()
                else:
                    train_losses[key] += float(value)
            
            # Evaluation metrics
            eval_metrics = comprehensive_evaluation(
                model, predictions, true_labels, instance_labels, 
                candidate_labels, None, true_operator
            )
            
            for key, value in eval_metrics.items():
                if value is not None:
                    train_metrics[key].append(value)
            
            progress_bar.set_postfix({
                'loss': total_loss.item(),
                'bag_acc': eval_metrics['bag_level_accuracy']
            })
        
        # Average training metrics
        avg_train_losses = {k: v / len(train_loader) for k, v in train_losses.items()}
        avg_train_metrics = {}
        for k, v in train_metrics.items():
            if v:
                # Aggregate dict metrics (e.g., operator_scores) by averaging numeric values
                if isinstance(v[0], dict):
                    all_keys = set()
                    for d in v:
                        if isinstance(d, dict):
                            all_keys.update(d.keys())
                    aggregated_dict = {}
                    for key in all_keys:
                        values = [d.get(key) for d in v if isinstance(d, dict) and key in d]
                        if not values:
                            continue
                        if isinstance(values[0], dict):
                            inner_keys = set()
                            for inner in values:
                                if isinstance(inner, dict):
                                    inner_keys.update(inner.keys())
                            inner_agg = {}
                            for inner_key in inner_keys:
                                inner_vals = [
                                    inner.get(inner_key)
                                    for inner in values
                                    if isinstance(inner, dict) and inner_key in inner
                                ]
                                if inner_vals and all(isinstance(x, (int, float, np.number)) for x in inner_vals):
                                    inner_agg[inner_key] = np.mean(inner_vals)
                            aggregated_dict[key] = inner_agg if inner_agg else None
                        elif all(isinstance(x, (int, float, np.number)) for x in values):
                            aggregated_dict[key] = np.mean(values)
                    avg_train_metrics[k] = aggregated_dict if aggregated_dict else None
                # Only compute mean for numeric values
                elif all(isinstance(x, (int, float, np.number)) for x in v):
                    avg_train_metrics[k] = np.mean(v)
                else:
                    # For non-numeric values (like operator_prediction), take the most common
                    from collections import Counter
                    most_common = Counter(v).most_common(1)[0][0]
                    avg_train_metrics[k] = most_common
            else:
                avg_train_metrics[k] = None
        
        train_history.append({
            'losses': avg_train_losses,
            'metrics': avg_train_metrics
        })
        
        # Validation phase
        if val_loader:
            model.eval()
            val_metrics = defaultdict(list)
            val_losses = defaultdict(float)
            
            with torch.no_grad():
                for batch in val_loader:
                    (img1, img2), true_labels, candidate_labels, instance_labels = batch
                    
                    img1 = img1.to(device)
                    img2 = img2.to(device)
                    true_labels = true_labels.to(device)
                    
                    predictions = model((img1, img2), candidate_labels, mode=mode, fixed_operator=true_operator)
                    
                    loss_dict = model.compute_unified_loss(
                        predictions, true_labels, candidate_labels, None, true_operator
                    )
                    
                    for key, value in loss_dict.items():
                        if isinstance(value, torch.Tensor):
                            val_losses[key] += value.item()
                        else:
                            val_losses[key] += float(value)
                    
                    eval_metrics = comprehensive_evaluation(
                        model, predictions, true_labels, instance_labels,
                        candidate_labels, None, true_operator
                    )
                    
                    for key, value in eval_metrics.items():
                        if value is not None:
                            val_metrics[key].append(value)
            
            avg_val_losses = {k: v / len(val_loader) for k, v in val_losses.items()}
            avg_val_metrics = {}
            for k, v in val_metrics.items():
                if v:
                    # Aggregate dict metrics (e.g., operator_scores) by averaging numeric values
                    if isinstance(v[0], dict):
                        all_keys = set()
                        for d in v:
                            if isinstance(d, dict):
                                all_keys.update(d.keys())
                        aggregated_dict = {}
                        for key in all_keys:
                            values = [d.get(key) for d in v if isinstance(d, dict) and key in d]
                            if not values:
                                continue
                            if isinstance(values[0], dict):
                                inner_keys = set()
                                for inner in values:
                                    if isinstance(inner, dict):
                                        inner_keys.update(inner.keys())
                                inner_agg = {}
                                for inner_key in inner_keys:
                                    inner_vals = [
                                        inner.get(inner_key)
                                        for inner in values
                                        if isinstance(inner, dict) and inner_key in inner
                                    ]
                                    if inner_vals and all(isinstance(x, (int, float, np.number)) for x in inner_vals):
                                        inner_agg[inner_key] = np.mean(inner_vals)
                                aggregated_dict[key] = inner_agg if inner_agg else None
                            elif all(isinstance(x, (int, float, np.number)) for x in values):
                                aggregated_dict[key] = np.mean(values)
                        avg_val_metrics[k] = aggregated_dict if aggregated_dict else None
                    # Only compute mean for numeric values
                    elif all(isinstance(x, (int, float, np.number)) for x in v):
                        avg_val_metrics[k] = np.mean(v)
                    else:
                        # For non-numeric values (like operator_prediction), take the most common
                        from collections import Counter
                        most_common = Counter(v).most_common(1)[0][0]
                        avg_val_metrics[k] = most_common
                else:
                    avg_val_metrics[k] = None
            
            val_acc = avg_val_metrics.get('bag_level_accuracy', 0.0)
            scheduler.step(avg_val_losses['total_loss'])
            
            val_history.append({
                'losses': avg_val_losses,
                'metrics': avg_val_metrics
            })
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = model.state_dict().copy()
            
            print(f"\nEpoch {epoch+1}:")
            print(f"  Train Loss: {avg_train_losses['total_loss']:.4f}")
            print(f"  Train Bag Acc: {avg_train_metrics['bag_level_accuracy']:.4f}")
            print(f"  Val Loss: {avg_val_losses['total_loss']:.4f}")
            print(f"  Val Bag Acc: {val_acc:.4f}")
            if avg_val_metrics.get('operator_prediction'):
                print(f"  Predicted Operator: {avg_val_metrics['operator_prediction']}")
    
    # Load best model
    if 'best_model_state' in locals():
        model.load_state_dict(best_model_state)
    
    # Test evaluation
    if test_loader:
        test_metrics = evaluate_on_test(model, test_loader, device, true_operator, mode=mode)
        return model, train_history, val_history, test_metrics
    
    return model, train_history, val_history, None


def evaluate_on_test(model, test_loader, device, true_operator=None, mode='unified'):
    """Evaluate on test set"""
    model.eval()
    all_metrics = defaultdict(list)
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            (img1, img2), true_labels, candidate_labels, instance_labels = batch
            
            img1 = img1.to(device)
            img2 = img2.to(device)
            true_labels = true_labels.to(device)
            
            predictions = model((img1, img2), candidate_labels, mode=mode, fixed_operator=true_operator)
            
            eval_metrics = comprehensive_evaluation(
                model, predictions, true_labels, instance_labels,
                candidate_labels, None, true_operator
            )
            
            for key, value in eval_metrics.items():
                if value is not None:
                    all_metrics[key].append(value)
    
    # Aggregate
    final_metrics = {}
    for k, v in all_metrics.items():
        if v:
            # Check if first element is a dict (like operator_scores)
            if isinstance(v[0], dict):
                # Aggregate dictionaries by averaging values (supports nested dicts)
                all_keys = set()
                for d in v:
                    if isinstance(d, dict):
                        all_keys.update(d.keys())
                
                aggregated_dict = {}
                for key in all_keys:
                    values = [d.get(key) for d in v if isinstance(d, dict) and key in d]
                    if not values:
                        continue
                    if isinstance(values[0], dict):
                        inner_keys = set()
                        for inner in values:
                            if isinstance(inner, dict):
                                inner_keys.update(inner.keys())
                        inner_agg = {}
                        for inner_key in inner_keys:
                            inner_vals = [
                                inner.get(inner_key)
                                for inner in values
                                if isinstance(inner, dict) and inner_key in inner
                            ]
                            if inner_vals and all(isinstance(x, (int, float, np.number)) for x in inner_vals):
                                inner_agg[inner_key] = np.mean(inner_vals)
                        aggregated_dict[key] = inner_agg if inner_agg else None
                    elif all(isinstance(x, (int, float, np.number)) for x in values):
                        aggregated_dict[key] = np.mean(values)
                final_metrics[k] = aggregated_dict if aggregated_dict else None
            # Only compute mean for numeric values
            elif all(isinstance(x, (int, float, np.number)) for x in v):
                final_metrics[k] = np.mean(v)
            else:
                # For non-numeric values (like operator_prediction), take the most common
                from collections import Counter
                most_common = Counter(v).most_common(1)[0][0]
                final_metrics[k] = most_common
        else:
            final_metrics[k] = None
    
    return final_metrics


# ============================================================================
# Statistical Validation
# ============================================================================

def run_statistical_validation_unified(args, train_dataset, test_dataset, 
                                       num_runs=10, true_operator=None):
    """
    Run unified framework multiple times for statistical validation
    """
    all_results = []
    
    print(f"\nRunning statistical validation ({num_runs} runs)...")
    
    for run in tqdm(range(num_runs), desc="Statistical runs"):
        seed = 42 + run
        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        
        # Create data loaders
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True,
            collate_fn=train_dataset.collate_fn
        )
        
        val_size = int(0.1 * len(train_dataset))
        train_size = len(train_dataset) - val_size
        train_subset, val_subset = torch.utils.data.random_split(
            train_dataset, [train_size, val_size]
        )
        
        train_subset_loader = torch.utils.data.DataLoader(
            train_subset, batch_size=args.batch_size, shuffle=True,
            collate_fn=train_dataset.collate_fn
        )
        
        val_loader = torch.utils.data.DataLoader(
            val_subset, batch_size=args.batch_size, shuffle=False,
            collate_fn=train_dataset.collate_fn
        )
        
        test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=args.batch_size, shuffle=False,
            collate_fn=test_dataset.collate_fn
        )
        
        # Create model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = UnifiedMIPLLFramework(
            max_label=18 if args.dataset == 'add' else (81 if args.dataset == 'multiply' else 15),
            use_learnable_tp=True,
            use_candidates=True
        ).to(device)
        
        # Train
        try:
            model, train_hist, val_hist, test_metrics = train_unified_framework(
                model, train_subset_loader, val_loader, test_loader,
                args, device, true_operator, mode='unified'
            )
            
            all_results.append({
                'run': run,
                'test_metrics': test_metrics,
                'final_val_acc': val_hist[-1]['metrics']['bag_level_accuracy'] if val_hist else None,
            })
        except Exception as e:
            print(f"  Run {run+1} failed: {e}")
            continue
    
    # Aggregate statistics
    if all_results:
        test_accs = [r['test_metrics']['bag_level_accuracy'] 
                     for r in all_results if r['test_metrics']]
        instance_accs = [r['test_metrics']['instance_level_accuracy']
                        for r in all_results if r['test_metrics']]
        
        stats = {
            'num_runs': len(all_results),
            'test_bag_accuracy': {
                'mean': np.mean(test_accs) if test_accs else 0.0,
                'std': np.std(test_accs) if test_accs else 0.0,
                'ci_95': compute_confidence_interval(test_accs, 0.95) if test_accs else (0, 0),
            },
            'test_instance_accuracy': {
                'mean': np.mean(instance_accs) if instance_accs else 0.0,
                'std': np.std(instance_accs) if instance_accs else 0.0,
                'ci_95': compute_confidence_interval(instance_accs, 0.95) if instance_accs else (0, 0),
            },
        }
        
        return stats, all_results
    
    return None, []


def compute_confidence_interval(values, confidence=0.95):
    """Compute confidence interval"""
    if not values or len(values) < 2:
        return (0, 0)
    
    mean = np.mean(values)
    std = np.std(values, ddof=1)
    n = len(values)
    
    try:
        from scipy import stats
        t_value = stats.t.ppf((1 + confidence) / 2, df=n-1)
        margin = t_value * std / np.sqrt(n)
    except ImportError:
        # Fallback: use normal approximation (z-value)
        # For 95% CI, z ≈ 1.96
        z_value = 1.96 if confidence == 0.95 else 2.576  # 99% CI
        margin = z_value * std / np.sqrt(n)
    
    return (mean - margin, mean + margin)


# ============================================================================
# Main Unified Experiment Runner
# ============================================================================

def run_unified_experiments(args, operation='add', num_runs=5, use_learnable_tp=True):
    """
    Run unified experiments with all improvements
    """
    print("="*80)
    print("Unified MI-PLL Framework with TP/CP/OP Semantics")
    print("="*80)
    print(f"Operation: {operation.upper()}")
    print(f"Unified Learning: enabled")
    print(f"Bidirectional Reasoning: enabled")
    print(f"Structure Discovery: {'Learnable TP' if use_learnable_tp else 'Candidate Search'}")
    print(f"Statistical Validation: {num_runs} runs")
    print("="*80)
    
    # Load dataset
    dataset_path = os.path.join(_REPO_ROOT, 'data', 'mipll', f'mnist_mipll_{operation}.pt')
    if not os.path.exists(dataset_path):
        print(f"[ERROR] Dataset not found: {dataset_path}")
        return None
    
    data = torch.load(dataset_path, map_location='cpu')
    train_dataset = data['train_dataset']
    test_dataset = data['test_dataset']
    
    # Create data loaders
    val_size = int(0.1 * len(train_dataset))
    train_size = len(train_dataset) - val_size
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size]
    )
    
    train_loader = torch.utils.data.DataLoader(
        train_subset, batch_size=args.batch_size, shuffle=True,
        collate_fn=train_dataset.collate_fn
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_subset, batch_size=args.batch_size, shuffle=False,
        collate_fn=train_dataset.collate_fn
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=test_dataset.collate_fn
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create unified model
    max_label = 18 if operation == 'add' else (81 if operation == 'multiply' else 15)
    model = UnifiedMIPLLFramework(
        max_label=max_label,
        use_learnable_tp=use_learnable_tp,
        use_candidates=True
    ).to(device)
    
    # Train
    print("\n[1/2] Training unified framework...")
    model, train_hist, val_hist, test_metrics = train_unified_framework(
        model, train_loader, val_loader, test_loader,
        args, device, true_operator=operation, mode='unified'
    )
    
    # Statistical validation
    print("\n[2/2] Statistical validation...")
    stats, all_results = run_statistical_validation_unified(
        args, train_dataset, test_dataset, num_runs=num_runs, true_operator=operation
    )
    
    # Print results
    print("\n" + "="*80)
    print("FINAL RESULTS")
    print("="*80)
    
    if test_metrics:
        print(f"\nSingle Run Results:")
        print(f"  Bag-level Accuracy: {test_metrics['bag_level_accuracy']:.4f}")
        print(f"  Instance-level Accuracy: {test_metrics['instance_level_accuracy']:.4f}")
        if test_metrics.get('constraint_satisfaction_rate'):
            print(f"  Constraint Satisfaction: {test_metrics['constraint_satisfaction_rate']:.4f}")
        if test_metrics.get('operator_prediction'):
            print(f"  Predicted Operator: {test_metrics['operator_prediction']}")
    
    if stats:
        print(f"\nStatistical Validation ({stats['num_runs']} runs):")
        print(f"  Bag Accuracy: {stats['test_bag_accuracy']['mean']:.4f} ± {stats['test_bag_accuracy']['std']:.4f}")
        print(f"  95% CI: {stats['test_bag_accuracy']['ci_95']}")
        print(f"  Instance Accuracy: {stats['test_instance_accuracy']['mean']:.4f} ± {stats['test_instance_accuracy']['std']:.4f}")
        print(f"  95% CI: {stats['test_instance_accuracy']['ci_95']}")
    
    return {
        'model': model,
        'train_history': train_hist,
        'val_history': val_hist,
        'test_metrics': test_metrics,
        'statistical_validation': stats,
        'all_runs': all_results,
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Run unified MI-PLL experiments')
    parser.add_argument('--operation', type=str, default='add', choices=['add', 'multiply', 'xor'])
    parser.add_argument('--num_runs', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--no-learnable-tp', action='store_true', help='Use candidate search instead of learnable TP')
    
    args = parser.parse_args()
    
    class Config:
        dataset = args.operation
        dataset_type = 'mnist_mipll'
        batch_size = args.batch_size
        epochs = args.epochs
        lr = args.lr
        infer_step = 3
        e = 2
    
    config = Config()
    
    results = run_unified_experiments(
        config,
        operation=args.operation,
        num_runs=args.num_runs,
        use_learnable_tp=not args.no_learnable_tp
    )

