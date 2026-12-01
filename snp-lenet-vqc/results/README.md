# Results

These are the outputs of the notebook `notebooks/snp_vqc_neurocomputing.ipynb`. Accuracies are in %, and `pp` means percentage points. Model checkpoints (`ckpt/*.pt`, about 210 MB) are not stored in git; get them from the GitHub Release `checkpoints.zip` and unzip it here.

Every run is identified as `<task>_<dataset>_<variant>_s<seed>`. Binary runs with 50 % input noise use the prefix `binary_noise50_`.

## Top level: main grid, T = 15

| File | Content |
|---|---|
| `runs.jsonl` | One JSON line per finished run: accuracies, parameters, training time, SN P statistics (`snp_firing_per_img`, `snp_reference_verified`, learned-Π `snp_n_syn` / `snp_c` / `snp_d`). This file is the resume log. |
| `runs_multiclass.csv`, `summary_multiclass.csv`, `summary_multiclass.png` | Per-run rows and mean ± std for the 10-class task (MNIST, Fashion-MNIST, KMNIST, CIFAR-10) |
| `runs_binary*.csv`, `summary_binary*.csv/png` | Binary QSNN protocol, clean and with 50 % additive noise |
| `runs_multiclass_frac{1,5,10}.csv`, `summary_multiclass_frac*.csv` | N5: low-data regime with 1 %, 5 % and 10 % of the training set |
| `paired_tests_*.txt` | Paired t-tests of each variant against `full` |
| `stats_multiclass.txt` | N3: Friedman test, average ranks, Wilcoxon + Holm |
| `component_tests_multiclass.csv` | Paired effect of each added component: mean diff, 95 % CI, d_z, Holm p, verdict |
| `robustness.csv`, `robustness_summary.csv`, `robustness_auc.csv` | v1 robustness run (superseded by v2) |
| `robustness_v2*.csv` | N4: corruptions, FGSM, PGD-50 with restarts, and transfer attacks on the full test set |
| `autoattack.csv`, `autoattack_summary.csv` | N4b: APGD-CE, APGD-T and Square at ε = 0.1, 1000 test points |
| `cost_table.csv` | N6: parameters, MACs, SOPs, spikes, and estimated energy (45 nm, nJ per image) |
| `noisy_vqc_*.csv` | N7: VQC under depolarizing noise, readout error and finite shots (`_v2` = gate-level noise, full test set) |
| `tsweep_accuracy.csv`, `tsweep_effects.csv`, `tsweep_slopes.csv`, `tsweep_FashionMNIST.png` | N10: T sweep and OLS trend of the component effects |
| `curves_*.png` | Training curves (seed 0) |
| `snp_system.txt` | The fixed formal SN P system Π (rules and synapses) |
| `history/*.json` | Per-epoch training / validation curves of every run |
| `learned_snp/*.txt` | The SN P system learned by each `learn_*` run |

## Sub-folders

| Folder | Content |
|---|---|
| `main_T25/` | N8b: the main table repeated at T = 25 (5 seeds), with its own statistics and component tests |
| `sens_T{5,10,25}/`, `sens_depth{1,2,5}/` | N8: sensitivity of `full` on MNIST to T and VQC depth (3 seeds) |
| `tsweep_T{10,15,25,40}/` | N10: per-T runs on Fashion-MNIST (5 seeds) |
| `rescale_T25/` | N11: VQC input-rescaling variants, `component_tests_rescale.csv`, and N12 `vqc_input_diagnostics.csv` |
| `smoke/` | Smoke-test run (1 epoch, small subset) |
