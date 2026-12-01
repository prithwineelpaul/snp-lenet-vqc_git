# SN P-LeNet → Formal Spiking Neural P System → Variational Quantum Head

Code, results and statistics for a hybrid image classifier that chains

1. **SN P-LeNet encoder.** A LeNet-5 whose units are non-leaky, spike-consuming SN P-style neurons (rule `a^{≥θ}/a^θ → a`). It is trained with a fast-sigmoid surrogate gradient and outputs integer spike counts in `[0, T]`.
2. **Formal spiking neural P system Π.** 16 input neurons σ_i with multi-resolution firing/forgetting rules, and 8 output neurons τ_j with overlapping receptive fields. Π runs exactly in the forward pass (a vectorised engine checked against a step-by-step regex reference simulator) and is crossed with a straight-through estimator in the backward pass. A **learnable Π** variant trains the synapses and rule thresholds.
3. **Quantum head.** An 8-qubit VQC (RY angle encoding θ = π·z, `StronglyEntanglingLayers`, ⟨Z⟩ readout; PennyLane `default.qubit`) or an 8-qubit QCNN, followed by a linear classifier.

The ablation grid separates the contribution of each component: the SN P neuron, the Π system (fixed or learnable), and the VQC/QCNN. It does this against parameter-matched classical heads, a rule-free receptive-field sum, a leaky LIF network and ANN LeNets, with paired Friedman / Wilcoxon–Holm statistics over 5–10 seeds.

> Experiments were prepared for submission to *Neurocomputing* (Elsevier).

---

## Repository layout

```
.
├── notebooks/
│   └── snp_vqc_neurocomputing.ipynb   # original notebook (v3) with all outputs
├── src/
│   └── snp_vqc.py                     # library: every definition cell of the notebook, in order
├── scripts/
│   ├── run_experiments.py             # CLI, one sub-command per "Run" cell of the notebook
│   └── pack_checkpoints.sh            # zip ckpt/ folders for a GitHub Release
├── results/                           # all CSV / TXT / PNG / JSON results (checkpoints excluded)
│   └── README.md                      # file-by-file description
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Installation

```bash
git clone https://github.com/<user>/snp-lenet-vqc.git
cd snp-lenet-vqc
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
# GPU: install the CUDA build of PyTorch first, see https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

The encoder, the SN P layer and the classical heads run on CUDA when it is available. The PennyLane heads (`default.qubit`) run on the CPU by design. Datasets are downloaded by torchvision into `./data`.

## Quick start

```bash
python scripts/run_experiments.py selftest   # SN P engine == regex reference (seconds)
python scripts/run_experiments.py smoke      # 1 epoch on a small MNIST subset (~2-5 min)
```

Or open `notebooks/snp_vqc_neurocomputing.ipynb` and run it top to bottom.

## Reproducing the paper experiments

Runs are appended to `<out_dir>/runs.jsonl`, and finished runs are skipped, so any command can be stopped and resumed. The default `--out-dir` is `./snp_vqc_results`.

| Notebook | Command | What it does |
|---|---|---|
| Multiclass grid | `grid --task multiclass` | 7 core variants, MNIST + Fashion-MNIST, 3 seeds |
| Binary grid | `grid --task binary` and `grid --task binary --noise 0.5` | QSNN protocol (MNIST 0 vs 1, Fashion-MNIST shirt vs trouser), clean and noisy |
| N1 | `grid --seeds 0-9 --variants full full_qcnn no_snp no_vqc classical_matched snn_readout ann_lenet ann_bottleneck` | Main table, 10 seeds |
| N2 / N2b | `grid --datasets CIFAR10 KMNIST --seeds 0-4 --variants all` and `grid --seeds 0-9 --variants all ann_lenet_at` | Extra datasets; learnable Π, LIF, adversarially trained ANN |
| N3 | `stats` and `stats --ref snn_readout` | Friedman, average ranks, Wilcoxon–Holm, component tests |
| N4 / N4b | `robustness`, `autoattack` | Corruptions, FGSM, PGD-50, transfer, APGD-CE/APGD-T/Square |
| N5 | `lowdata` | 1 %, 5 % and 10 % of the training set |
| N6 | `cost` | Params, MACs, SOPs, spikes, 45 nm energy, circuit resources |
| N7 | `noisy-vqc` | Depolarizing gate noise, readout error, finite shots |
| N8 | `sensitivity` | T ∈ {5, 10, 25}, VQC depth ∈ {1, 2, 5} |
| N8b | `grid --seeds 0-4 --variants all --T 25 --sub-dir main_T25` then `stats --sub-dir main_T25 --ref snn_readout` | Main table at T = 25 |
| N10 | `tsweep` | T sweep (10/15/25/40) with an OLS trend test of component effects |
| N11 | `rescale` | VQC input rescaling (affine / BatchNorm + sigmoid) |
| N12 | `diagnostics` | Angle range, pole saturation, Π levels, gradient norms |
| N9 | `report` | Tables, plots and statistics from existing results |

Prefix every command with `python scripts/run_experiments.py`. Run `python scripts/run_experiments.py <cmd> -h` for its options.

`robustness`, `autoattack`, `cost`, `noisy-vqc` and `diagnostics` evaluate saved checkpoints. Train first, or download `checkpoints.zip` from the [Releases](../../releases) page and unzip it into the results folder.

## Variants

| Variant | Pipeline |
|---|---|
| `full` | SN P-LeNet → Π → VQC → linear |
| `full_qcnn` | SN P-LeNet → Π → QCNN → linear |
| `no_snp` | SN P-LeNet → rule-free receptive-field sum → VQC → linear |
| `no_vqc` | SN P-LeNet → Π → linear |
| `classical_matched` | SN P-LeNet → Π → parameter-matched classical head → linear |
| `learn_full` / `learn_no_vqc` | as `full` / `no_vqc` with a learnable Π (synapses + thresholds) |
| `snn_readout` | SN P-LeNet spike rates → linear (no Π, no VQC) |
| `lif_readout` | same with leaky LIF neurons (decay 0.9) |
| `ann_lenet` | classical LeNet-5 (tanh) |
| `ann_bottleneck` | LeNet-5 with the same 16 → 8 bottleneck |
| `ann_lenet_at` | `ann_lenet` with PGD adversarial training (ε = 0.1) |
| `full_affine`, `full_bn`, `learn_full_affine`, `classical_matched_affine` | N11 VQC input-rescaling variants |

Default configuration: T = 15, 16 encoder outputs, 8 qubits, VQC depth 3, 15 epochs (patience 5), batch 64, Adam (lr 1e-3; 1e-2 for quantum weights), weight decay 1e-4. The full list is in `Config` in `src/snp_vqc.py`.

## Results

Test accuracy (%), mean ± std over seeds. The full tables, per-seed runs and statistics are in [`results/`](results/README.md).

**Main table, T = 15** (MNIST / Fashion-MNIST: 10 seeds; KMNIST / CIFAR-10: 5 seeds; `results/summary_multiclass.csv`)

| Variant | MNIST | Fashion-MNIST | KMNIST | CIFAR-10 | Params, 1-channel (classical + quantum) |
|---|---|---|---|---|---|
| `full` | 97.81 ± 0.15 | 84.56 ± 0.41 | 89.07 ± 0.81 | 45.14 ± 2.30 | 62,307 + 72 |
| `full_qcnn` | 97.06 ± 0.25 | 82.56 ± 0.97 | 86.90 ± 1.04 | 37.06 ± 6.30 | 62,267 + 49 |
| `no_snp` | 97.90 ± 0.14 | 84.74 ± 0.62 | 89.34 ± 0.56 | 46.77 ± 1.53 | 62,307 + 72 |
| `no_vqc` | 98.03 ± 0.14 | 84.73 ± 0.51 | 90.04 ± 0.52 | 46.90 ± 1.06 | 62,307 + 0 |
| `classical_matched` | 97.97 ± 0.12 | 84.93 ± 0.40 | 89.81 ± 0.89 | 47.19 ± 1.52 | 62,379 + 0 |
| `learn_full` | 97.86 ± 0.19 | 84.46 ± 0.44 | 89.54 ± 0.58 | 45.76 ± 1.76 | 62,459 + 72 |
| `learn_no_vqc` | 98.01 ± 0.18 | 85.07 ± 0.38 | 90.05 ± 0.58 | 47.54 ± 1.65 | 62,459 + 0 |
| `snn_readout` | 98.10 ± 0.16 | 85.08 ± 0.36 | 90.56 ± 0.57 | 46.10 ± 2.22 | 62,387 + 0 |
| `lif_readout` | 97.69 ± 0.20 | 84.10 ± 0.47 | 89.48 ± 0.59 | 46.35 ± 0.93 | 62,387 + 0 |
| `ann_bottleneck` | 98.64 ± 0.11 | 88.88 ± 0.20 | 92.79 ± 0.28 | 53.92 ± 0.51 | 62,442 + 0 |
| `ann_lenet` | 98.87 ± 0.09 | 89.48 ± 0.17 | 93.93 ± 0.14 | 56.27 ± 0.59 | 61,706 + 0 |
| `ann_lenet_at` | 98.99 ± 0.05 | 79.45 ± 0.23 | – | – | 61,706 + 0 |

**Main table, T = 25** (5 seeds; `results/main_T25/summary_multiclass.csv`)

| Variant | MNIST | Fashion-MNIST |
|---|---|---|
| `full` | 98.58 ± 0.13 | 87.21 ± 0.27 |
| `full_qcnn` | 98.19 ± 0.27 | 86.28 ± 0.60 |
| `no_snp` | 98.71 ± 0.11 | 87.75 ± 0.28 |
| `no_vqc` | 98.77 ± 0.09 | 87.68 ± 0.46 |
| `classical_matched` | 98.75 ± 0.17 | 87.66 ± 0.24 |
| `learn_full` | 98.67 ± 0.05 | 86.98 ± 0.67 |
| `learn_no_vqc` | 98.81 ± 0.11 | 87.62 ± 0.64 |
| `snn_readout` | 98.72 ± 0.13 | 87.30 ± 0.46 |
| `lif_readout` | 98.67 ± 0.02 | 87.09 ± 0.16 |
| `ann_bottleneck` | 98.70 ± 0.12 | 88.84 ± 0.10 |
| `ann_lenet` | 98.90 ± 0.10 | 89.50 ± 0.13 |

Paired component tests (Holm-corrected) are in `results/component_tests_multiclass.csv` and `results/main_T25/component_tests_multiclass.csv`:

- **T = 15.** The non-leaky SN P neuron beats a leaky LIF neuron on MNIST, Fashion-MNIST and KMNIST. The QCNN head is worse than the VQC head on MNIST and Fashion-MNIST. Adding the VQC on fixed Π lowers accuracy on MNIST. No dataset shows a significant VQC gain over the parameter-matched classical head.
- **T = 25.** Fixed Π improves on the direct spiking readout on Fashion-MNIST, and learnable Π does so on MNIST. On Fashion-MNIST, `full` is below both `no_snp` and `classical_matched`. The LIF and QCNN effects are no longer significant, and on MNIST the gap to `ann_bottleneck` closes.
- The encoder gap to `ann_bottleneck` and the fixed-Π benefit both shift with T (OLS trend, `results/tsweep_slopes.csv`).

## Reproducibility notes

- Every SN P run checks the vectorised Π engine against the regex reference simulator on real test images (`snp_reference_verified` in `runs.jsonl`).
- The Π actually used is written to `snp_system.txt`. The learned systems are in `learned_snp/*.txt`.
- Seeds fix Python, NumPy and PyTorch. CUDA kernels may still introduce small run-to-run differences.
- The notebook was run on a local GPU (kernel "Python (PyTorch GPU)"). The `Config` paths switch to `/kaggle/working` automatically on Kaggle.

## Citation

See [`CITATION.cff`](CITATION.cff). The paper reference will be added on acceptance.

## License

MIT. See [`LICENSE`](LICENSE).
