"""
Dataset utilities for MI-PLL experiments
Contains MNISTMIPLLDataset class needed for loading saved datasets
"""

import torch
import torch.utils.data as data
import random
from typing import Optional, Callable, List, Tuple

# Optional import - only needed if creating new datasets
try:
    import torchvision
except ImportError:
    torchvision = None


# Transition functions
def addition(labels):
    """Sum the labels."""
    return sum(labels)


def multiplication(labels):
    """Multiply the labels."""
    result = 1
    for label in labels:
        result *= label
    return result


def xor_operation(labels):
    """XOR the labels."""
    result = labels[0]
    for label in labels[1:]:
        result ^= label
    return result


def max_operation(labels):
    """Max of the labels."""
    return max(labels) if labels else 0


# Map transition function names to their implementations
TRANSITION_FUNCTIONS = {
    "add": addition,
    "multiply": multiplication,
    "xor": xor_operation,
    "max": max_operation
}


class MNISTMIPLLDataset(data.Dataset):
    """Multi-Instance Partial Label Learning Dataset for MNIST."""

    def __init__(
        self,
        root: str,
        train: bool = True,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        download: bool = True,
        transition_fn: str = "add",   # Which transition function to use
        noise_ratio: float = 0.3,     # Fraction of feasible labels used as PLL distractors
        num_candidate_labels: int = 3,# Total number of candidate labels (true + distractors)
        op_noise_ratio: float = 0.0,  # Probability of corrupting the observed bag label
                                       # to a random feasible label (used in the OP-noise
                                       # sensitivity study). 0.0 = clean OP; 0.9 = nearly random OP.
    ):
        # Contains a MNIST dataset
        self.mnist_dataset = torchvision.datasets.MNIST(
            root,
            train=train,
            transform=transform,
            target_transform=target_transform,
            download=download,
        )

        self.index_map = list(range(len(self.mnist_dataset)))
        random.shuffle(self.index_map)

        # Set up the transition function
        if transition_fn not in TRANSITION_FUNCTIONS:
            raise ValueError(f"Unknown transition function: {transition_fn}")
        self.transition_fn = TRANSITION_FUNCTIONS[transition_fn]
        self.transition_fn_name = transition_fn

        # For creating partial label sets
        self.noise_ratio = noise_ratio
        self.num_candidate_labels = num_candidate_labels
        self.op_noise_ratio = op_noise_ratio

        # Maximum possible label value depends on the transition function
        if transition_fn == "add":
            self.max_label = 18  # 9 + 9 = 18
        elif transition_fn == "multiply":
            self.max_label = 81  # 9 * 9 = 81
        elif transition_fn == "xor":
            self.max_label = 15  # Maximum XOR value for digits 0-9
        elif transition_fn == "max":
            self.max_label = 9  # Max digit value for digits 0-9
        else:
            self.max_label = 99  # Default high value

        # Set of bag labels that are actually reachable under the active
        # transition function on the digit domain {0,...,9}^2. For
        # multiplication this is a strict subset of [0, max_label]: only
        # 37 of the 82 candidates are images of some (a, b). The OP-noise
        # corruption and the PLL noise-candidate sampler both draw from
        # this feasible set so corrupted/noise labels remain consistent
        # with the operator's range. Without this restriction, multiply
        # OP-noise was sampling labels (e.g. 11, 13, 17) that no
        # (a, b) pair can produce, which made the soft TP unable to
        # explain a fraction of the corrupted bags and biased the
        # consistency-ratio study.
        self.feasible_labels = sorted({
            self.transition_fn([a, b])
            for a in range(10) for b in range(10)
        })

    def __len__(self):
        return len(self.mnist_dataset) // 2

    def __getitem__(self, idx):
        # Get 2 data points
        idx1 = self.index_map[idx * 2]
        idx2 = self.index_map[idx * 2 + 1]

        img1, digit1 = self.mnist_dataset[idx1]
        img2, digit2 = self.mnist_dataset[idx2]

        # Apply transition function to get the true bag label
        true_label = self.transition_fn([digit1, digit2])

        # Optional OP corruption: with probability op_noise_ratio, replace the
        # observed bag label with a uniformly-random bag label drawn from the
        # operator's feasible image set on the digit domain. Instance labels
        # and transition rule remain unchanged;
        # only the supervision signal is noised. Restricting to feasible
        # labels matters for multiplication, whose image is a strict subset
        # of [0, max_label]; without this restriction the noise distribution
        # included impossible-under-multiply labels that no (a, b) pair can
        # produce, which biased the OP-noise consistency-ratio study.
        observed_label = true_label
        if self.op_noise_ratio > 0.0 and random.random() < self.op_noise_ratio:
            feasible = [v for v in self.feasible_labels if v != true_label]
            if feasible:
                observed_label = random.choice(feasible)

        # Create candidate label set (partial labels)
        # Include the observed label and some random false positives.
        candidate_labels = [observed_label]

        # Add noise labels (false positives)
        # noise_ratio is the fraction of the label universe to use as noise candidates.
        # E.g. for add (universe size 18), noise_ratio=0.3 → ~5 noise labels.
        # For xor (universe size 15), noise_ratio=0.3 → ~4 noise labels.
        # This is semantically correct: same ratio, different absolute counts per task.

        # Build the universe of possible noise labels (excluding the *observed* label).
        # Using observed_label keeps the candidate set consistent with the (possibly
        # corrupted) supervision actually exposed to the learner. The universe is
        # the operator's feasible image set for the same reason as the OP-noise
        # corruption above: PLL noise labels should be valid operator outputs.
        possible_noise_labels = [v for v in self.feasible_labels if v != observed_label]

        # desired_num_noise = noise_ratio * universe_size (proper ratio semantics)
        desired_num_noise = max(1, round(self.noise_ratio * len(possible_noise_labels)))

        # Cap by num_candidate_labels - 1 (always keep room for the true label)
        if self.num_candidate_labels > 1:
            num_noise_labels = min(self.num_candidate_labels - 1, desired_num_noise)
        else:
            num_noise_labels = desired_num_noise

        noise_labels = random.sample(possible_noise_labels, min(num_noise_labels, len(possible_noise_labels)))
        candidate_labels.extend(noise_labels)

        # If we have fewer than num_candidate_labels, we can optionally add more
        # But this should only happen if num_candidate_labels > 1 + num_noise_labels
        # For now, we'll respect noise_ratio and not force num_candidate_labels
        # (This makes noise_ratio the primary control, num_candidate_labels is just a max)

        # Shuffle the candidate labels
        random.shuffle(candidate_labels)

        # Return bag of images, the OBSERVED (possibly noised) label for training,
        # and candidate labels. Note: we return observed_label here so the
        # supervision signal during training reflects the OP corruption; the
        # *true* bag label can still be recovered as transition_fn([digit1,digit2]).
        return ([img1, img2], observed_label, candidate_labels, [digit1, digit2])

    @staticmethod
    def collate_fn(batch):
        # Process batches of bags
        all_images_1 = []
        all_images_2 = []
        true_labels = []
        candidate_labels = []
        instance_labels = []

        for images, true_label, candidates, digits in batch:
            all_images_1.append(images[0])
            all_images_2.append(images[1])
            true_labels.append(true_label)
            candidate_labels.append(candidates)
            instance_labels.append(digits)

        # Convert to tensors
        all_images_1 = torch.stack(all_images_1)
        all_images_2 = torch.stack(all_images_2)
        true_labels = torch.tensor(true_labels)

        return ((all_images_1, all_images_2), true_labels, candidate_labels, instance_labels)

