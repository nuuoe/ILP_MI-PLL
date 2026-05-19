# ILP_MI-PLL

Reference implementation of a **three-predicate logical semantics (CP / TP / OP)** for
**Multi-Instance Partial Label Learning (MI-PLL)**, evaluated through a differentiable
inductive logic programming backend.

The CP/TP/OP framework decomposes MI-PLL learning into three explicit symbolic
components:

- **CP** (Classifier Predicate) — per-instance label predictions
- **TP** (Transition Predicate) — symbolic aggregation rule, drawn from a finite
  candidate set
- **OP** (Observed Predicate) — weak bag-level supervision

The framework supports two inductive tasks:

1. **Scenario 1: TP inference** — given OP and a competent CP, identify the
   aggregation operator σ.
2. **Scenario 2: CP inference** — given OP and a fixed TP, recover instance-level
   classifier outputs.

## Installation

```bash
conda env create -f environment.yml
conda activate alphailp
```

The framework depends on a vendored copy of [αILP](https://github.com/ml-research/alphaILP)
(included as `alphailp/`).

## Repository layout

```
ILP_MI-PLL/
├── mipll/                    Core framework
│   ├── mipll_unified_framework.py   UnifiedMIPLLFramework + LearnableTP + CPClassifier
│   ├── train_alphailp_mipll.py      NSFReasoner-backed Scenario-2 trainer
│   ├── mipll_alphailp_prototype.py  Scenario-1 / Scenario-2 αILP integration
│   └── dataset_utils.py             MNIST MI-PLL bag dataset
│
├── alphailp/                 Vendored αILP (third-party, used as-is)
│
├── experiments/              One script per experimental claim
│   ├── unified_ablations.py           unified-model ablations (no CP / no TP / OP-only)
│   ├── tp_inference.py                Scenario-1 TP inference (strong/random CP)
│   ├── cp_inference.py                Scenario-2 CP inference (strong/weak CP)
│   ├── op_noise_sensitivity.py        OP-noise sensitivity scan
│   ├── background_knowledge_size.py   background-knowledge size scan
│   ├── supervision_quality.py         candidate-label count (supervision strength) scan
│   ├── eplus_eminus_tracking.py       hard E⁺/E⁻ counting during TP discovery
│   ├── cp_tp_interdependence.py       cold / warm / oracle CP × TP discovery
│   ├── scenario2_isolation.py         Scenario-2 CP recovery with known TP
│   ├── complexity_ordering.py         CP-budget vs TP-convergence scan (H₊ < H_× < H_⊕)
│   ├── data_efficiency.py             bag-count threshold for reliable TP discovery
│   └── xor_collapse.py                XOR seed-collapse analysis (bimodality, prevention)
│
├── data/lang/                αILP language files (mode declarations)
├── environment.yml           conda environment
└── requirements.txt          pip requirements
```

MNIST is downloaded automatically by torchvision on first run (cached
under `data/MNIST/`).

## Quick start

**Reproduce the main ablation table** (full model vs no-CP / no-TP / OP-only across
operators `+`, `×`, `⊕`):

```bash
python experiments/unified_ablations.py
```

**Scenario 1 — TP inference under strong vs random CP**:

```bash
python experiments/tp_inference.py
```

**Scenario 2 — CP inference under strong vs weak CP**:

```bash
python experiments/cp_inference.py
```

**OP-noise sensitivity scan**:

```bash
python experiments/op_noise_sensitivity.py
```

**Background-knowledge size scan**:

```bash
python experiments/background_knowledge_size.py
```

Each experiment script writes JSON + Markdown results into `results/`.

## Key components

- `mipll/mipll_unified_framework.py` — `UnifiedMIPLLFramework` wires together the
  classifier predicate (CP), a learnable transition predicate (TP) via
  Gumbel-softmax over candidate operators, and the OP weak-supervision signal.
- `mipll/dataset_utils.py` — constructs MNIST MI-PLL bags with weak aggregate
  labels and a candidate label set.
- `experiments/{unified_ablations,tp_inference,cp_inference,op_noise_sensitivity}.py` — main experimental drivers.

## Operator coverage

The framework currently supports permutation-invariant operators:

- `add` — addition, satisfies both 1- and *M*-unambiguity
- `multiply` — satisfies *M*- but not 1-unambiguity (zero-attractor)
- `xor` — satisfies 1- but not *M*-unambiguity (diagonal collapse)

The `TP_C` Boolean formula and order-sensitive operators (subtraction, division)
are theoretically supported but not in the current experimental suite.

## License

Released under the MIT License (see `LICENSE`).

The vendored `alphailp/` subdirectory retains its original license; see
`alphailp/LICENSE` for details.
