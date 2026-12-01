#!/usr/bin/env python
"""Command-line runner for the SN P-LeNet -> SN P system -> VQC experiments.

Every sub-command maps to one "Run" cell of notebooks/snp_vqc_neurocomputing.ipynb.
Runs are resumable: finished runs in <out_dir>/runs.jsonl are skipped.

Examples
--------
python scripts/run_experiments.py selftest
python scripts/run_experiments.py smoke
python scripts/run_experiments.py grid --task multiclass --seeds 0-9 \
       --variants full full_qcnn no_snp no_vqc classical_matched snn_readout ann_lenet ann_bottleneck
python scripts/run_experiments.py grid --task binary --noise 0.5
python scripts/run_experiments.py stats --ref snn_readout
python scripts/run_experiments.py tsweep --datasets FashionMNIST --seeds 0-4
python scripts/run_experiments.py report
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import snp_vqc as S  # noqa: E402

VARIANTS_NC = S.Config.variants + ("ann_bottleneck",)
VARIANTS_ALL = VARIANTS_NC + ("learn_full", "learn_no_vqc", "lif_readout")


def seeds_arg(s):
    """'0-9' -> (0..9); '0,3,5' -> (0, 3, 5)."""
    if "-" in s:
        a, b = map(int, s.split("-"))
        return tuple(range(a, b + 1))
    return tuple(int(x) for x in s.split(","))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default="./snp_vqc_results")
    p.add_argument("--data-root", default="./data")
    p.add_argument("--num-workers", type=int, default=None)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest", help="formal SN P engine vs regex reference simulator")
    sub.add_parser("smoke", help="1 epoch, tiny subset, MNIST, seed 0 (~2-5 min)")

    g = sub.add_parser("grid", help="main experiment grid (sections Multiclass/Binary, N1, N2, N2b, N8b)")
    g.add_argument("--task", choices=("multiclass", "binary"), default="multiclass")
    g.add_argument("--noise", type=float, default=0.0, help="binary task: additive uniform noise level")
    g.add_argument("--datasets", nargs="+", default=None, help="MNIST FashionMNIST KMNIST CIFAR10")
    g.add_argument("--variants", nargs="+", default=None,
                   help=f"default: Config.variants. 'all' = {' '.join(VARIANTS_ALL)}")
    g.add_argument("--seeds", type=seeds_arg, default=None)
    g.add_argument("--epochs", type=int, default=None)
    g.add_argument("--T", type=int, default=None, help="encoder time steps (default 15)")
    g.add_argument("--q-depth", type=int, default=None, help="VQC layers (default 3)")
    g.add_argument("--encoding", choices=("direct", "rate"), default=None)
    g.add_argument("--sub-dir", default=None, help="write into <out_dir>/<sub_dir> (e.g. main_T25)")

    st = sub.add_parser("stats", help="N3: Friedman, ranks, Wilcoxon-Holm + component tests")
    st.add_argument("--ref", default="full")
    st.add_argument("--sub-dir", default=None)

    r = sub.add_parser("robustness", help="N4: corruptions, FGSM, PGD-50, transfer (needs checkpoints)")
    r.add_argument("--seeds", type=seeds_arg, default=(0, 1, 2, 3, 4))
    a = sub.add_parser("autoattack", help="N4b: APGD-CE / APGD-T / Square (needs auto-attack package)")
    a.add_argument("--seeds", type=seeds_arg, default=(0, 1, 2))
    a.add_argument("--eps", type=float, default=0.1)
    a.add_argument("--n", type=int, default=1000)
    ld = sub.add_parser("lowdata", help="N5: 1 %% / 5 %% / 10 %% of the training set")
    ld.add_argument("--seeds", type=seeds_arg, default=(0, 1, 2))
    sub.add_parser("cost", help="N6: params, MACs, SOPs, spikes, energy + circuit resources")
    nv = sub.add_parser("noisy-vqc", help="N7: depolarizing + readout noise + finite shots")
    nv.add_argument("--datasets", nargs="+", default=("MNIST", "FashionMNIST"))
    nv.add_argument("--variants", nargs="+", default=("full", "learn_full"))
    se = sub.add_parser("sensitivity", help="N8: T in {5,10,25} and VQC depth in {1,2,5} (MNIST, full)")
    se.add_argument("--seeds", type=seeds_arg, default=(0, 1, 2))
    ts = sub.add_parser("tsweep", help="N10: T sweep + OLS trend of component effects")
    ts.add_argument("--Ts", type=int, nargs="+", default=(10, 15, 25, 40))
    ts.add_argument("--datasets", nargs="+", default=("FashionMNIST",))
    ts.add_argument("--seeds", type=seeds_arg, default=(0, 1, 2, 3, 4))
    rs = sub.add_parser("rescale", help="N11: VQC input rescaling (affine / BN) at T = 25")
    rs.add_argument("--datasets", nargs="+", default=("FashionMNIST",))
    rs.add_argument("--seeds", type=seeds_arg, default=(0, 1, 2, 3, 4))
    dg = sub.add_parser("diagnostics", help="N12: what angles does the VQC receive? (needs checkpoints)")
    dg.add_argument("--datasets", nargs="+", default=("FashionMNIST",))
    dg.add_argument("--seeds", type=seeds_arg, default=(0, 1, 2, 3, 4))
    sub.add_parser("report", help="N9: tables + plots + statistics from existing results")

    args = p.parse_args()

    # The library reads RUN as a module-level default; update it in place.
    S.RUN.update(out_dir=args.out_dir, data_root=args.data_root)
    if args.num_workers is not None:
        S.RUN["num_workers"] = args.num_workers
    S.EXISTING_T_DIRS = {15: args.out_dir, 25: os.path.join(args.out_dir, "main_T25")}
    S.device_info()
    out = args.out_dir

    if args.cmd == "selftest":
        S.self_tests(S.make_config())
    elif args.cmd == "smoke":
        S.run_grid(S.make_config(datasets=("MNIST",), seeds=(0,), epochs=1, quick=True,
                                 out_dir=os.path.join(out, "smoke")))
    elif args.cmd == "grid":
        kw = dict(task=args.task, noise_level=args.noise)
        if args.datasets:
            if "FashionMNIST" in args.datasets:
                S.prefetch_fashionmnist(args.data_root)
            kw["datasets"] = tuple(args.datasets)
        if args.variants:
            kw["variants"] = VARIANTS_ALL if args.variants == ["all"] else tuple(args.variants)
        for k, v in (("seeds", args.seeds), ("epochs", args.epochs), ("T", args.T),
                     ("q_depth", args.q_depth), ("input_encoding", args.encoding)):
            if v is not None:
                kw[k] = v
        if args.sub_dir:
            kw["out_dir"] = os.path.join(out, args.sub_dir)
        S.run_grid(S.make_config(**kw))
    elif args.cmd == "stats":
        d = os.path.join(out, args.sub_dir) if args.sub_dir else None
        S.stats_report(out_dir=d, task="multiclass", ref=args.ref)
        S.component_tests(out_dir=d, task="multiclass")
    elif args.cmd == "robustness":
        S.robustness(seeds=args.seeds)
    elif args.cmd == "autoattack":
        S.autoattack_eval(seeds=args.seeds, eps=args.eps, n=args.n)
    elif args.cmd == "lowdata":
        S.run_low_data(seeds=args.seeds)
    elif args.cmd == "cost":
        S.cost_table()
        S.circuit_resources()
    elif args.cmd == "noisy-vqc":
        for ds in args.datasets:
            for var in args.variants:
                print(ds, var)
                print(S.noisy_vqc_eval(ds, variant=var))
    elif args.cmd == "sensitivity":
        for T in (5, 10, 25):
            S.run_grid(S.make_config(task="multiclass", datasets=("MNIST",), variants=("full",),
                                     seeds=args.seeds, T=T, out_dir=os.path.join(out, f"sens_T{T}")))
        for d in (1, 2, 5):
            S.run_grid(S.make_config(task="multiclass", datasets=("MNIST",), variants=("full",),
                                     seeds=args.seeds, q_depth=d,
                                     out_dir=os.path.join(out, f"sens_depth{d}")))
    elif args.cmd == "tsweep":
        S.t_sweep(Ts=tuple(args.Ts), datasets=tuple(args.datasets), seeds=args.seeds)
        S.t_sweep_report(Ts=tuple(args.Ts), datasets=tuple(args.datasets))
    elif args.cmd == "rescale":
        S.run_rescaling(datasets=tuple(args.datasets), seeds=args.seeds, T=25)
        S.rescale_report(T=25)
    elif args.cmd == "diagnostics":
        S.vqc_input_diagnostics(S.rescale_dir(25), datasets=tuple(args.datasets), seeds=args.seeds, T=25)
    elif args.cmd == "report":
        S.report(out)
        S.stats_report(task="multiclass")
        S.stats_report(task="multiclass", ref="snn_readout")
        S.component_tests(task="multiclass")


if __name__ == "__main__":
    main()
