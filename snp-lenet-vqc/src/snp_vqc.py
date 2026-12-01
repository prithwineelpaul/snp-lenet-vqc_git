"""SN P-LeNet -> formal spiking neural P system -> variational quantum head.

Library version of notebooks/snp_vqc_neurocomputing.ipynb (definition cells only,
extracted verbatim and in notebook order). Experiments are launched from
scripts/run_experiments.py or from the notebook.

Edit ``RUN`` (or pass CLI flags to run_experiments.py) to change datasets, seeds, etc.
"""


import argparse
import dataclasses
import itertools
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset, random_split

try:
    import pennylane as qml
except ImportError:  # only VQC variants need it
    qml = None


def device_info():
    print(f"torch {torch.__version__} | CUDA available: {torch.cuda.is_available()} | "
          f"pennylane {qml.__version__ if qml else 'n/a'}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("WARNING: CUDA not available -> running on CPU.")



# =============================================================================
# 2. Configuration
# =============================================================================


@dataclass
class Config:
    datasets: Tuple[str, ...] = ("MNIST", "FashionMNIST")   # + "CIFAR10"
    variants: Tuple[str, ...] = ("full", "full_qcnn", "no_snp", "no_vqc",
                                 "classical_matched", "snn_readout", "ann_lenet")
    task: str = "multiclass"        # "multiclass" (10 classes) or "binary" (QSNN protocol)
    noise_level: float = 0.0        # additive uniform noise x' = min(1, x + level*U[0,1))
    seeds: Tuple[int, ...] = (0, 1, 2)
    epochs: int = 15
    patience: int = 5
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    lr_quantum: float = 1e-2        # VQC rotation angles
    T: int = 15                     # encoder time steps (max spike count)
    input_encoding: str = "direct"  # "direct" (constant current) or "rate"
    n_features: int = 16            # encoder output neurons = Pi input neurons
    n_qubits: int = 8               # = Pi output neurons
    q_depth: int = 3
    surrogate_slope: float = 25.0
    rate_floor: float = 0.10        # dead-neuron guard on encoder output neurons
    rate_reg: float = 1.0           # weight of the lower-bound rate penalty
    leak: float = 0.9               # membrane decay of the lif_readout baseline (1.0 = SN P neuron)
    lr_snp: float = 5e-3            # learnable Pi: synapse gates + thresholds
    snp_c_max: int = 4              # learnable Pi: max input-rule threshold c_i
    snp_d_max: int = 6              # learnable Pi: max output-rule threshold d_j
    at_eps: float = 0.1             # *_at variants: L_inf budget of PGD adversarial training
    at_steps: int = 5               # *_at variants: PGD steps per training batch
    val_frac: float = 0.1
    num_workers: int = 0 if os.name == "nt" or sys.platform == "darwin" else 2
    verify_images: int = 64         # test images checked against reference simulator
    quick: bool = False             # tiny subset smoke test
    out_dir: str = ("/kaggle/working/snp_vqc_results"
                    if os.path.isdir("/kaggle/working") else "./snp_vqc_results")
    data_root: str = ("/kaggle/working/data"
                      if os.path.isdir("/kaggle/working") else "./data")



# =============================================================================
# 3. Run settings (replaces the CLI arguments)
# =============================================================================


RUN = dict(
    datasets=None,          # e.g. ["MNIST"]
    variants=None,          # e.g. ["full", "no_snp"]
    seeds=None,             # e.g. [0]
    epochs=None,
    patience=None,
    batch_size=None,
    num_workers=None,
    T=None,
    input_encoding=None,    # "direct" or "rate"
    quick=False,            # tiny-subset run
    out_dir="./snp_vqc_results",
    data_root="./data",
    noise_levels=[0.0, 0.5],  # for the binary experiment
)



# =============================================================================
# 4. Helpers: config builder, run tag, seeding
# =============================================================================


def make_config(run: dict = RUN, **base) -> Config:
    """Build a Config for one experiment; RUN overrides win over the experiment defaults."""
    cfg = Config(**base)
    over = {}
    for k in ("datasets", "variants", "seeds", "epochs", "patience", "batch_size",
              "num_workers", "T", "input_encoding", "out_dir", "data_root"):
        v = run.get(k)
        if v is not None:
            over[k] = tuple(v) if isinstance(v, list) else v
    if run.get("quick"):
        over["quick"] = True
    # experiment-specific out_dir (e.g. smoke) must win over RUN["out_dir"]
    if "out_dir" in base:
        over["out_dir"] = base["out_dir"]
    cfg = dataclasses.replace(cfg, **over)
    if cfg.quick:
        cfg = dataclasses.replace(cfg, epochs=min(cfg.epochs, 1), seeds=cfg.seeds[:1])
    return cfg


def run_tag(cfg: Config) -> str:
    return cfg.task + (f"_noise{int(round(cfg.noise_level * 100))}" if cfg.noise_level > 0 else "")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



# =============================================================================
# 5. Data
# =============================================================================


# Binary pairs follow Chen et al. (Neurocomputing 493, 2022) / Chen et al. "Quantum
# Spike Neural Network": MNIST 0 (positive) vs 1; Fashion-MNIST shirt (6) vs trouser (1).
BINARY_PAIRS = {"MNIST": (0, 1), "FashionMNIST": (6, 1), "CIFAR10": (3, 5)}

DATASETS = {
    "MNIST": (torchvision.datasets.MNIST, 1, True),
    "FashionMNIST": (torchvision.datasets.FashionMNIST, 1, True),
    "CIFAR10": (torchvision.datasets.CIFAR10, 3, False),
}


class AdditiveNoise(torch.utils.data.Dataset):
    """Fixed (per-index seeded) additive uniform noise, applied to train, val and
    test alike. Our reading of the "50 % random noise" condition of Chen et al.
    (2022, Fig. 10b/d), whose noisy images keep the digit on a noisy background;
    the paper does not define the noise model precisely."""

    def __init__(self, base, level: float, seed: int):
        self.base, self.level, self.seed = base, level, seed

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + i)
        return (x + self.level * torch.rand(x.shape, generator=g)).clamp(max=1.0), y


def get_loaders(name: str, cfg: Config, seed: int):
    ds_cls, in_ch, pad = DATASETS[name]
    tf = [transforms.Pad(2)] if pad else []          # 28x28 -> 32x32 (LeNet-5)
    tf.append(transforms.ToTensor())                  # values in [0, 1]
    tf = transforms.Compose(tf)
    n_classes = 10
    tt = None
    if cfg.task == "binary":
        pos, neg = BINARY_PAIRS[name]
        tt = (lambda y, pos=pos: 0 if int(y) == pos else 1)
        n_classes = 2
    train_full = ds_cls(root=cfg.data_root, train=True, download=True,
                        transform=tf, target_transform=tt)
    test_ds = ds_cls(root=cfg.data_root, train=False, download=True,
                     transform=tf, target_transform=tt)
    if cfg.task == "binary":
        keep = lambda d: [i for i, y in enumerate(torch.as_tensor(d.targets).tolist())
                          if y in BINARY_PAIRS[name]]
        train_full, test_ds = Subset(train_full, keep(train_full)), Subset(test_ds, keep(test_ds))

    n_val = int(cfg.val_frac * len(train_full))
    train_ds, val_ds = random_split(
        train_full, [len(train_full) - n_val, n_val],
        generator=torch.Generator().manual_seed(seed))

    if cfg.noise_level > 0:
        train_ds = AdditiveNoise(train_ds, cfg.noise_level, 1)
        val_ds = AdditiveNoise(val_ds, cfg.noise_level, 2)
        test_ds = AdditiveNoise(test_ds, cfg.noise_level, 3)

    if cfg.quick:
        train_ds = Subset(train_ds, range(min(1024, len(train_ds))))
        val_ds = Subset(val_ds, range(min(256, len(val_ds))))
        test_ds = Subset(test_ds, range(min(512, len(test_ds))))

    g = torch.Generator().manual_seed(seed)
    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers,
              pin_memory=torch.cuda.is_available())
    return (DataLoader(train_ds, shuffle=True, generator=g, **kw),
            DataLoader(val_ds, shuffle=False, **kw),
            DataLoader(test_ds, shuffle=False, **kw),
            in_ch, n_classes)



# =============================================================================
# 6. SN P-style spiking neurons + LeNet encoders
# =============================================================================


class SpikeFn(torch.autograd.Function):
    """Heaviside forward (exact spiking); fast-sigmoid derivative backward."""

    @staticmethod
    def forward(ctx, v, slope):
        ctx.save_for_backward(v)
        ctx.slope = slope
        return (v >= 0).to(v.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        (v,) = ctx.saved_tensors
        return grad_out / (ctx.slope * v.abs() + 1.0) ** 2, None


class SNPNeuron(nn.Module):
    """Non-leaky threshold neuron with spike consumption.

    Charge u integrates incoming (weighted) spikes. Firing rule
    a^{>=theta}/a^{theta} -> a: if u >= theta, emit one spike and consume
    theta units of charge (subtractive reset). No leak, no decay — matching
    SN P neurons, which only lose spikes by applying rules.
    leak < 1 turns it into a conventional leaky integrate-and-fire neuron
    (used only by the lif_readout baseline).
    """

    def __init__(self, theta: float = 1.0, slope: float = 25.0, leak: float = 1.0):
        super().__init__()
        self.theta, self.slope, self.leak = theta, slope, leak

    def forward(self, current, u):
        u = self.leak * u + current   # leak = 1: SN P neuron; leak < 1: standard LIF
        s = SpikeFn.apply(u - self.theta, self.slope)
        u = u - s.detach() * self.theta
        return s, u


class SNPLeNetEncoder(nn.Module):
    """LeNet-5 topology whose units are SN P-style spiking neurons.

    Returns integer-valued spike counts per output neuron (0..T), which are
    the initial configuration of the formal SN P system.
    """

    def __init__(self, in_ch: int, n_out: int, T: int, encoding: str, slope: float,
                 leak: float = 1.0):
        super().__init__()
        self.T, self.encoding = T, encoding
        self.c1 = nn.Conv2d(in_ch, 6, 5)     # 32 -> 28
        self.s2 = nn.AvgPool2d(2)            # 28 -> 14
        self.c3 = nn.Conv2d(6, 16, 5)        # 14 -> 10
        self.s4 = nn.AvgPool2d(2)            # 10 -> 5
        self.c5 = nn.Conv2d(16, 120, 5)      # 5 -> 1
        self.f6 = nn.Linear(120, 84)
        self.out = nn.Linear(84, n_out)
        self.n1, self.n2, self.n3, self.n4, self.n5 = (
            SNPNeuron(1.0, slope, leak) for _ in range(5))
        # Default PyTorch init leaves >75 % of output neurons silent for all T
        # steps (Pi would receive almost no spikes). Kaiming-normal x2 with zero
        # bias gives ~15-30 % firing per layer at init on digit images.
        for mod in self.modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(mod.weight, nonlinearity="linear")
                mod.weight.data.mul_(2.0)
                nn.init.zeros_(mod.bias)

    def forward(self, x):
        u1 = u2 = u3 = u4 = u5 = 0.0
        counts = 0.0
        for _ in range(self.T):
            inp = torch.bernoulli(x) if self.encoding == "rate" else x
            s1, u1 = self.n1(self.s2(self.c1(inp)), u1)
            s2, u2 = self.n2(self.s4(self.c3(s1)), u2)
            s3, u3 = self.n3(self.c5(s2).flatten(1), u3)
            s4, u4 = self.n4(self.f6(s3), u4)
            s5, u5 = self.n5(self.out(s4), u5)
            counts = counts + s5
        return counts  # float tensor holding integers in [0, T]


class ClassicLeNet(nn.Module):
    def __init__(self, in_ch: int, n_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 6, 5), nn.Tanh(), nn.AvgPool2d(2),
            nn.Conv2d(6, 16, 5), nn.Tanh(), nn.AvgPool2d(2),
            nn.Conv2d(16, 120, 5), nn.Tanh(), nn.Flatten(),
            nn.Linear(120, 84), nn.Tanh(), nn.Linear(84, n_classes))

    def forward(self, x):
        return self.net(x)



# =============================================================================
# 7. Formal SN P system
# =============================================================================


@dataclass(frozen=True)
class Rule:
    """Firing rule E/a^c -> a^p (p >= 1) or forgetting rule a^s -> lambda (p = 0)."""
    regex: str
    consume: int
    produce: int

    @property
    def forgetting(self) -> bool:
        return self.produce == 0

    def applicable(self, n: int) -> bool:
        return n >= self.consume and re.fullmatch(self.regex, "a" * n) is not None

    def latex(self) -> str:
        if self.forgetting:
            return f"a^{{{self.consume}}} \\to \\lambda"
        e = re.sub(r"a\{(\d+)\}", r"a^{\1}", self.regex).replace("a*", "a^{*}")
        rhs = "a" if self.produce == 1 else f"a^{{{self.produce}}}"
        return f"{e}/a^{{{self.consume}}} \\to {rhs}"


def firing(c: int, p: int = 1) -> Rule:            # a^c a* / a^c -> a^p
    return Rule(regex=f"a{{{c}}}a*", consume=c, produce=p)


def forgetting(s: int) -> Rule:                     # a^s -> lambda
    return Rule(regex=f"a{{{s}}}", consume=s, produce=0)


class FormalSNPSystem:
    """Pi = (O={a}, sigma_1..sigma_m, syn, in, out), no delays.

    Semantics: at each global step every neuron with an applicable rule applies
    exactly one (system is checked to be deterministic); spikes produced are
    sent along all outgoing synapses and are available at the next step;
    output neurons also send them to the environment. Computation halts when
    no rule is applicable anywhere. Result = spikes sent to the environment.
    """

    def __init__(self, rules: List[List[Rule]], synapses: List[Tuple[int, int]],
                 input_ids: List[int], output_ids: List[int], input_max: int,
                 names: Optional[List[str]] = None):
        self.rules, self.synapses = rules, synapses
        self.input_ids, self.output_ids = input_ids, output_ids
        self.m = len(rules)
        self.names = names or [f"sigma_{k+1}" for k in range(self.m)]
        self.pre = {j: [i for (i, jj) in synapses if jj == j] for j in range(self.m)}
        self._validate_structure()
        self.n_max = self._capacity_bound(input_max)
        self._check_rules_up_to(self.n_max)
        self._build_tables()

    # ---- static checks of the SN P definition ----------------------------
    def _validate_structure(self):
        for (i, j) in self.synapses:
            assert i != j, "syn must be irreflexive"
        for k, rs in enumerate(self.rules):
            fire = [r for r in rs if not r.forgetting]
            for f in (r for r in rs if r.forgetting):
                for e in fire:  # standard restriction: a^s not in L(E)
                    assert re.fullmatch(e.regex, "a" * f.consume) is None, \
                        f"{self.names[k]}: forgetting a^{f.consume} conflicts with {e.regex}"

    def _capacity_bound(self, input_max: int) -> int:
        # every neuron emits at most one spike per step and an input neuron fires
        # at most input_max times; bound = initial + total incoming production
        emit = {k: (input_max if k in self.input_ids else 0) for k in range(self.m)}
        for _ in range(self.m):  # propagate (acyclic topology assumed)
            for j in range(self.m):
                inc = sum(emit[i] * max((r.produce for r in self.rules[i]), default=0)
                          for i in self.pre[j])
                emit[j] = max(emit[j], (input_max if j in self.input_ids else 0) + inc)
        return max(emit.values())

    def _check_rules_up_to(self, n_max: int):
        for k, rs in enumerate(self.rules):
            for n in range(n_max + 1):
                app = [r for r in rs if r.applicable(n)]
                assert len(app) <= 1, f"{self.names[k]} is nondeterministic at a^{n}"

    def _build_tables(self):
        N = self.n_max + 1
        cons = torch.zeros(self.m, N, dtype=torch.long)
        prod = torch.zeros(self.m, N, dtype=torch.long)
        kind = torch.zeros(self.m, N, dtype=torch.long)  # 0 none, 1 fire, 2 forget
        for k, rs in enumerate(self.rules):
            for n in range(N):
                for r in rs:
                    if r.applicable(n):           # table derived from the regexes
                        cons[k, n], prod[k, n] = r.consume, r.produce
                        kind[k, n] = 2 if r.forgetting else 1
        A = torch.zeros(self.m, self.m)
        for (i, j) in self.synapses:
            A[i, j] = 1.0
        self.cons_t, self.prod_t, self.kind_t, self.A = (
            cons.flatten(), prod.flatten(), kind.flatten(), A)
        self.out_mask = torch.zeros(self.m, dtype=torch.bool)
        self.out_mask[self.output_ids] = True

    # ---- vectorised exact simulation --------------------------------------
    @torch.no_grad()
    def run(self, initial: torch.Tensor, max_steps: int = 10_000):
        """initial: (B, |in|) non-negative integers. Returns env counts (B, |out|), stats."""
        dev = initial.device
        B, N = initial.shape[0], self.n_max + 1
        cfg = torch.zeros(B, self.m, dtype=torch.long, device=dev)
        cfg[:, self.input_ids] = initial.round().long()
        assert (cfg >= 0).all() and (cfg <= self.n_max).all()
        cons_t, prod_t, kind_t = (t.to(dev) for t in (self.cons_t, self.prod_t, self.kind_t))
        A = self.A.to(dev)
        offs = torch.arange(self.m, device=dev) * N
        env = torch.zeros(B, len(self.output_ids), dtype=torch.long, device=dev)
        n_fire = n_forget = 0
        steps = torch.zeros(B, dtype=torch.long, device=dev)
        for _ in range(max_steps):
            assert (cfg <= self.n_max).all(), "capacity bound violated"
            idx = cfg + offs
            kind = kind_t[idx]
            active = kind > 0
            if not active.any():
                break
            steps += active.any(dim=1).long()
            n_fire += int((kind == 1).sum())
            n_forget += int((kind == 2).sum())
            emitted = prod_t[idx]
            cfg = cfg - cons_t[idx] + (emitted.float() @ A).round().long()
            env += emitted[:, self.output_ids]
        else:
            raise RuntimeError("SN P system did not halt")
        return env, {"firing": n_fire, "forgetting": n_forget,
                     "steps_mean": steps.float().mean().item()}

    # ---- independent reference simulator (pure Python + re) ---------------
    def run_reference(self, initial: Sequence[int], max_steps: int = 10_000):
        cfg = [0] * self.m
        for k, n in zip(self.input_ids, initial):
            cfg[k] = int(n)
        env = [0] * len(self.output_ids)
        for _ in range(max_steps):
            chosen = []
            for k in range(self.m):
                app = [r for r in self.rules[k] if r.applicable(cfg[k])]
                if len(app) > 1:
                    raise RuntimeError("nondeterminism")
                chosen.append(app[0] if app else None)
            if all(c is None for c in chosen):
                return env
            emitted = [0] * self.m
            for k, r in enumerate(chosen):
                if r is not None:
                    cfg[k] -= r.consume
                    emitted[k] = r.produce
            for (i, j) in self.synapses:
                cfg[j] += emitted[i]
            for pos, o in enumerate(self.output_ids):
                env[pos] += emitted[o]
        raise RuntimeError("did not halt")

    # ---- surrogate Jacobian for STE (continuous relaxation) ---------------
    def relaxed_jacobian(self) -> torch.Tensor:
        """d out_j / d in_i of the relaxation floor(x/c) -> x/c, propagated
        through the (acyclic) synapse graph. Shape (|in|, |out|)."""
        rate = torch.zeros(self.m)
        for k, rs in enumerate(self.rules):
            f = [r for r in rs if not r.forgetting]
            rate[k] = (f[0].produce / f[0].consume) if f else 0.0
        # gain[k] = d(spikes emitted by k)/d(input i) via path sums
        J = torch.zeros(len(self.input_ids), self.m)
        for a, i in enumerate(self.input_ids):
            g = torch.zeros(self.m)
            g[i] = rate[i]
            for _ in range(self.m):
                g_new = g.clone()
                for j in range(self.m):
                    if self.pre[j]:
                        g_new[j] = rate[j] * sum(g[p] for p in self.pre[j])
                g_new[i] = rate[i]
                if torch.allclose(g_new, g):
                    break
                g = g_new
            J[a] = g
        return J[:, self.output_ids]

    def describe(self) -> str:
        lines = [f"Pi = (O={{a}}, sigma_1..sigma_{self.m}, syn, in, out)",
                 f"|syn| = {len(self.synapses)}; in = {[self.names[i] for i in self.input_ids][:4]}...; "
                 f"out = {[self.names[o] for o in self.output_ids]}"]
        for k in range(self.m):
            rs = "; ".join(r.latex() for r in self.rules[k])
            lines.append(f"  {self.names[k]}: R = {{ {rs} }}  pre = {[self.names[p] for p in self.pre[k]]}")
        return "\n".join(lines)


def build_default_snp(n_in: int, n_out: int, T: int) -> FormalSNPSystem:
    """Two-layer SN P system.

    Input layer sigma_i (i=1..n_in): multi-resolution thresholds c_i in {1,2,3}
        a^{c} a* / a^{c} -> a        (fires floor(n/c) times)
        a^{r} -> lambda, 1<=r<c       (forgets the remainder)
    Output layer tau_j (j=1..n_out): receives from 3 overlapping inputs
        {2j, 2j+1, 2j+2 mod n_in};  rule a^2 a* / a^2 -> a.
    """
    rules, names, synapses = [], [], []
    thr = [1 + (i % 3) for i in range(n_in)]
    for i in range(n_in):
        c = thr[i]
        rules.append([firing(c)] + [forgetting(r) for r in range(1, c)])
        names.append(f"sigma_{i+1}")
    for j in range(n_out):
        rules.append([firing(2)])
        names.append(f"tau_{j+1}")
        for i in sorted({(2 * j) % n_in, (2 * j + 1) % n_in, (2 * j + 2) % n_in}):
            synapses.append((i, n_in + j))
    return FormalSNPSystem(rules, synapses, list(range(n_in)),
                           list(range(n_in, n_in + n_out)), input_max=T, names=names)



# =============================================================================
# 8. SN P bridge (STE), SN P layer, receptive-field control, learnable SN P layer
# =============================================================================


class SNPBridge(torch.autograd.Function):
    """Forward: exact SN P computation. Backward: STE with relaxed Jacobian."""

    @staticmethod
    def forward(ctx, counts, system, J):
        out, stats = system.run(counts.detach())
        ctx.save_for_backward(J)
        ctx.stats = stats
        SNPBridge.last_stats = stats
        return out.to(counts.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        (J,) = ctx.saved_tensors
        return grad_out @ J.t(), None, None


class SNPLayer(nn.Module):
    def __init__(self, system: FormalSNPSystem, T: int):
        super().__init__()
        self.system = system
        self.register_buffer("J", system.relaxed_jacobian())
        o_max = system.run_reference([T] * len(system.input_ids))
        self.register_buffer("o_max", torch.tensor(o_max, dtype=torch.float).clamp(min=1))
        self.stats = {"firing": 0, "forgetting": 0, "steps_sum": 0.0, "images": 0}

    def forward(self, counts):
        out = SNPBridge.apply(counts, self.system, self.J)
        s = SNPBridge.last_stats
        self.stats["firing"] += s["firing"]
        self.stats["forgetting"] += s["forgetting"]
        self.stats["steps_sum"] += s["steps_mean"] * counts.shape[0]
        self.stats["images"] += counts.shape[0]
        return out / self.o_max  # normalised to [0, 1]

    def reset_stats(self):
        self.stats = {k: 0 for k in self.stats}


class ReceptiveFieldSum(nn.Module):
    """no_snp control: same synapse topology as Pi, but no rules (plain sums)."""

    def __init__(self, system: FormalSNPSystem, T: int):
        super().__init__()
        M = torch.zeros(len(system.input_ids), len(system.output_ids))
        pos = {k: a for a, k in enumerate(system.input_ids)}
        for b, o in enumerate(system.output_ids):
            for p in system.pre[o]:
                M[pos[p], b] = 1.0
        self.register_buffer("M", M)
        self.register_buffer("norm", M.sum(0) * T)

    def forward(self, counts):
        return (counts @ self.M) / self.norm


class LearnableSNPLayer(nn.Module):
    """Trainable formal SN P system Pi_theta (same neuron / rule schema as the fixed Pi).

    Everything that is learned stays DISCRETE in the forward pass, so the layer is
    always a legal SN P system that the exact engine / regex reference can run:
      * synapse set   syn = {(sigma_i, tau_j) : S_ij > 0}            (real S, hard gate)
      * input rules   a^{c_i} a* / a^{c_i} -> a ; a^r -> lambda (1 <= r < c_i),  c_i in 1..c_max
      * output rules  a^{d_j} a* / a^{d_j} -> a,                               d_j in 1..d_max
    Halting result (closed form, asserted against the engine in eval mode and in
    the self-tests):   out_j = floor( sum_{i in pre(j)} floor(n_i / c_i) / d_j ).
    Backward: straight-through estimator with the relaxation floor(x/c) -> x/c,
    a sigmoid surrogate for the synapse gate and identity for the rounded thresholds.
    Initialised AT the fixed Pi (same synapses / thresholds), so `learn_*` vs. the
    frozen variants isolates the effect of training the membrane system itself.
    """

    def __init__(self, init_system: FormalSNPSystem, T: int, c_max: int = 4, d_max: int = 6):
        super().__init__()
        self.T, self.c_max, self.d_max = T, c_max, d_max
        self.n_in, self.n_out = len(init_system.input_ids), len(init_system.output_ids)
        S = -torch.ones(self.n_in, self.n_out)
        pos = {k: a for a, k in enumerate(init_system.input_ids)}
        for b, o in enumerate(init_system.output_ids):
            for p in init_system.pre[o]:
                S[pos[p], b] = 1.0
        thr = lambda k: float(next(r.consume for r in init_system.rules[k] if not r.forgetting))
        self.S = nn.Parameter(0.5 * S)
        self.c_raw = nn.Parameter(torch.tensor([thr(k) for k in init_system.input_ids]))
        self.d_raw = nn.Parameter(torch.tensor([thr(k) for k in init_system.output_ids]))
        self.register_buffer("S_init", (S > 0).float())
        self._cache = (None, None)
        self.stats = {"firing": 0, "forgetting": 0, "steps_sum": 0.0, "images": 0}

    # ---- discrete parameters of the current system -------------------------
    def hard(self):
        M = (self.S.detach() > 0).float()
        c = self.c_raw.detach().clamp(1, self.c_max).round()
        d = self.d_raw.detach().clamp(1, self.d_max).round()
        return M, c, d

    @torch.no_grad()
    def project(self):
        """Keep the latent parameters inside the range where they can still flip."""
        self.S.clamp_(-1.0, 1.0)
        self.c_raw.clamp_(0.51, self.c_max + 0.49)
        self.d_raw.clamp_(0.51, self.d_max + 0.49)

    @property
    def system(self) -> FormalSNPSystem:
        """The formal SN P system currently encoded by the parameters (cached)."""
        M, c, d = self.hard()
        key = (tuple(M.flatten().long().tolist()), tuple(c.long().tolist()),
               tuple(d.long().tolist()))
        if self._cache[0] != key:
            rules, names, syn = [], [], []
            for i in range(self.n_in):
                ci = int(c[i])
                rules.append([firing(ci)] + [forgetting(r) for r in range(1, ci)])
                names.append(f"sigma_{i+1}")
            for j in range(self.n_out):
                rules.append([firing(int(d[j]))])
                names.append(f"tau_{j+1}")
                syn += [(i, self.n_in + j) for i in range(self.n_in) if M[i, j] > 0]
            self._cache = (key, FormalSNPSystem(
                rules, syn, list(range(self.n_in)),
                list(range(self.n_in, self.n_in + self.n_out)), input_max=self.T, names=names))
        return self._cache[1]

    def summary(self) -> Dict:
        M, c, d = self.hard()
        return {"snp_n_syn": int(M.sum()),
                "snp_syn_changed": int((M != self.S_init).sum()),
                "snp_c": ",".join(str(int(v)) for v in c),
                "snp_d": ",".join(str(int(v)) for v in d)}

    def forward(self, counts):
        M, c, d = self.hard()
        n = counts.detach().round().long()
        fired = torch.div(n, c.long(), rounding_mode="floor").to(counts.dtype)
        exact = torch.div((fired @ M).round().long(), d.long(),
                          rounding_mode="floor").to(counts.dtype)
        if not self.training:  # evaluation goes through the exact engine (and its statistics)
            env, st = self.system.run(counts.detach())
            assert torch.equal(env.to(exact.dtype), exact), "closed form != SN P engine"
            self.stats["firing"] += st["firing"]
            self.stats["forgetting"] += st["forgetting"]
            self.stats["steps_sum"] += st["steps_mean"] * counts.shape[0]
            self.stats["images"] += counts.shape[0]
        sig = torch.sigmoid(self.S)
        M_ste = M + sig - sig.detach()
        c_ste = self.c_raw + (c - self.c_raw).detach()
        d_ste = self.d_raw + (d - self.d_raw).detach()
        relaxed = (counts / c_ste) @ M_ste / d_ste
        out = relaxed + (exact - relaxed).detach()
        # normalise by the largest reachable output of the CURRENT system (inputs all = T)
        full_T = torch.full_like(c, float(self.T))
        omax_h = torch.div((torch.div(full_T.long(), c.long(), rounding_mode="floor").to(M.dtype)
                            @ M).round().long(), d.long(), rounding_mode="floor").to(counts.dtype)
        omax_r = (full_T / c_ste) @ M_ste / d_ste
        norm = (omax_r + (omax_h - omax_r).detach()).clamp(min=1.0)
        return out / norm  # in [0, 1]

    def reset_stats(self):
        self.stats = {k: 0 for k in self.stats}



# =============================================================================
# 9. Quantum and classical heads + Model
# =============================================================================


class VQCHead(nn.Module):
    """RY angle encoding (theta = pi * x) + StronglyEntanglingLayers, <Z_k> readout."""

    def __init__(self, n_qubits: int, depth: int):
        super().__init__()
        assert qml is not None, "pip install pennylane"
        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(k)) for k in range(n_qubits)]

        self.q = qml.qnn.TorchLayer(circuit, {"weights": (depth, n_qubits, 3)})

    def forward(self, x):
        dev = x.device
        y = self.q((math.pi * x).float().cpu())
        return y.to(dev)


class QCNNHead(nn.Module):
    """Quantum convolutional neural network (Cong, Choi & Lukin, Nat. Phys. 2019).

    8 qubits, RY(pi*x) embedding. Each convolution layer applies ONE shared
    two-qubit unitary (qml.ArbitraryUnitary, 15 params) to neighbouring pairs
    (translation invariance); each pooling layer couples a discarded qubit to
    its neighbour with controlled rotations (CRZ, X, CRX, X) and drops it.
    8 -> 4 -> 2 qubits; readout = computational-basis probabilities of the last
    two qubits (4 values). Total 3x15 + 2x2 = 49 parameters.
    """

    def __init__(self, n_qubits: int = 8):
        super().__init__()
        assert qml is not None, "pip install pennylane"
        assert n_qubits == 8, "QCNN head is laid out for 8 qubits"
        dev = qml.device("default.qubit", wires=n_qubits)

        def conv(w, wires):
            pairs = list(zip(wires[0::2], wires[1::2]))
            pairs += list(zip(wires[1::2], wires[2::2] + wires[:1]))
            for a, b in pairs:
                if a != b:
                    qml.ArbitraryUnitary(w, wires=[a, b])

        def pool(w, wires):
            kept = []
            for src, dst in zip(wires[0::2], wires[1::2]):
                qml.CRZ(w[0], wires=[src, dst])
                qml.PauliX(wires=src)
                qml.CRX(w[1], wires=[src, dst])
                qml.PauliX(wires=src)
                kept.append(dst)
            return kept

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs, conv_w, pool_w):
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            wires = list(range(n_qubits))
            conv(conv_w[0], wires)
            wires = pool(pool_w[0], wires)          # 8 -> 4
            conv(conv_w[1], wires)
            wires = pool(pool_w[1], wires)          # 4 -> 2
            qml.ArbitraryUnitary(conv_w[2], wires=wires)
            return qml.probs(wires=wires)

        self.q = qml.qnn.TorchLayer(circuit, {"conv_w": (3, 15), "pool_w": (2, 2)})
        self.out_dim = 4

    def forward(self, x):
        dev = x.device
        y = self.q((math.pi * x).float().cpu())
        return (y - 0.25).to(dev)   # centre the probability vector


class ClassicalMatchedHead(nn.Module):
    """Classical replacement for the VQC with the same parameter budget:
    Linear(8,8) with bias = 72 params = q_depth(3) x 8 qubits x 3 angles."""

    def __init__(self, n: int):
        super().__init__()
        self.lin = nn.Linear(n, n)  # 8*8 + 8 = 72 parameters

    def forward(self, x):
        return torch.tanh(self.lin(x))


class Model(nn.Module):
    """Variants
    full / full_qcnn / no_snp / no_vqc / classical_matched / snn_readout / ann_lenet  (original)
    learn_full     encoder -> LEARNABLE Pi -> VQC -> linear
    learn_no_vqc   encoder -> LEARNABLE Pi -> linear
    lif_readout    standard leaky (LIF, decay cfg.leak) spiking LeNet -> linear: the
                   conventional-SNN reference for the non-leaky SN P neuron
    (ann_bottleneck, ann_lenet_at, ann_bottleneck_at are added in the add-ons cell)
    """

    SPIKE_READOUT = ("snn_readout", "lif_readout")
    LINEAR_HEAD = ("no_vqc", "classical_matched", "learn_no_vqc") + SPIKE_READOUT

    def __init__(self, variant: str, in_ch: int, cfg: Config, n_classes: int = 10):
        super().__init__()
        self.variant = variant
        self.snp = None
        self.T = cfg.T
        self.last_rates = None
        if variant == "ann_lenet":
            self.body = ClassicLeNet(in_ch, n_classes)
            return
        self.encoder = SNPLeNetEncoder(in_ch, cfg.n_features, cfg.T, cfg.input_encoding,
                                       cfg.surrogate_slope,
                                       leak=cfg.leak if variant == "lif_readout" else 1.0)
        system = build_default_snp(cfg.n_features, cfg.n_qubits, cfg.T)
        if variant in self.SPIKE_READOUT:
            self.mid = nn.Identity()
            self.head = nn.Identity()
            self.cls = nn.Linear(cfg.n_features, n_classes)
            self.scale = 1.0 / cfg.T
            self._init_logit_scale()
            return
        self.scale = 1.0
        if variant == "no_snp":
            self.mid = ReceptiveFieldSum(system, cfg.T)
        elif variant in ("learn_full", "learn_no_vqc"):
            self.snp = LearnableSNPLayer(system, cfg.T, cfg.snp_c_max, cfg.snp_d_max)
            self.mid = self.snp
        else:
            self.snp = SNPLayer(system, cfg.T)
            self.mid = self.snp
        head_dim = cfg.n_qubits
        if variant in ("full", "no_snp", "learn_full"):
            self.head = VQCHead(cfg.n_qubits, cfg.q_depth)
        elif variant == "full_qcnn":
            self.head = QCNNHead(cfg.n_qubits)
            head_dim = self.head.out_dim
        elif variant == "classical_matched":
            self.head = ClassicalMatchedHead(cfg.n_qubits)
        elif variant in ("no_vqc", "learn_no_vqc"):
            self.head = nn.Identity()
        else:
            raise ValueError(variant)
        self.cls = nn.Linear(head_dim, n_classes)
        self._init_logit_scale()

    def _init_logit_scale(self):
        # 8 bounded features ([0,1] from Pi, [-1,1] from the VQC) give near-flat
        # softmax with a default-initialised head; a learnable temperature is
        # added to every non-ANN variant so the ablations stay comparable.
        self.logit_scale = nn.Parameter(torch.tensor(10.0))

    def forward(self, x):
        if self.variant == "ann_lenet":
            return self.body(x)
        counts = self.encoder(x)
        self.last_rates = counts / self.T  # per-neuron firing rate, for the regulariser
        z = self.mid(counts * self.scale) if self.variant in self.SPIKE_READOUT else self.mid(counts)
        if self.variant in self.LINEAR_HEAD:
            # centre [0,1] readouts for linear heads (the VQC receives theta = pi*z
            # and its <Z> outputs are already centred in [-1, 1])
            z = 2.0 * z - 1.0
        return self.logit_scale * self.cls(self.head(z))


def count_params(model: nn.Module) -> Tuple[int, int]:
    q = sum(p.numel() for n, p in model.named_parameters() if ".q." in n or n.startswith("head.q"))
    total = sum(p.numel() for p in model.parameters())
    return total - q, q



# =============================================================================
# 10. Training / evaluation
# =============================================================================


def evaluate(model, loader, device):
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss_sum += F.cross_entropy(out, y, reduction="sum").item()
            correct += (out.argmax(1) == y).sum().item()
            n += y.numel()
    return loss_sum / n, correct / n


def verify_snp_fidelity(model, loader, device, n_images: int) -> bool:
    """Run real test images through the encoder and compare the vectorised SN P
    engine with the step-by-step regex reference simulator, image by image."""
    if model.snp is None:
        return True
    model.eval()
    checked = 0
    with torch.no_grad():
        for x, _ in loader:
            counts = model.encoder(x.to(device))
            fast, _ = model.snp.system.run(counts)
            for c, f in zip(counts.cpu().round().long().tolist(), fast.cpu().tolist()):
                ref = model.snp.system.run_reference(c)
                if ref != f:
                    raise AssertionError(f"SN P engine mismatch: in={c} ref={ref} fast={f}")
                checked += 1
                if checked >= n_images:
                    return True
    return True


def pgd_attack(model, x, y, eps, steps, alpha=None, restarts=1):
    """FGSM (steps=1) or L_inf PGD with random restarts (per-sample worst case).
    Through Pi the gradient is the STE (= BPDA). Direct input encoding is
    deterministic, so no expectation-over-transformation is needed; with
    input_encoding="rate" average the gradient over several forward passes instead."""
    if eps == 0:
        return x
    alpha = alpha or (eps if steps == 1 else 2.5 * eps / steps)
    best, fooled = None, torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
    for _ in range(max(1, restarts)):
        x_adv = x.clone().detach()
        if steps > 1:
            x_adv = (x_adv + torch.empty_like(x_adv).uniform_(-eps, eps)).clamp(0, 1)
        for _ in range(steps):
            x_adv.requires_grad_(True)
            loss = F.cross_entropy(model(x_adv), y)
            g, = torch.autograd.grad(loss, x_adv)
            x_adv = x_adv.detach() + alpha * g.sign()
            x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0, 1)
        x_adv = x_adv.detach()
        if restarts <= 1:
            return x_adv
        with torch.no_grad():
            wrong = model(x_adv).argmax(1) != y
        if best is None:
            best = x_adv.clone()
        else:
            new = wrong & ~fooled
            best[new] = x_adv[new]
        fooled |= wrong
    return best


def train_one(dataset: str, variant: str, seed: int, cfg: Config, device) -> Dict:
    set_seed(seed)
    train_loader, val_loader, test_loader, in_ch, n_classes = get_loaders(dataset, cfg, seed)
    model = Model(variant, in_ch, cfg, n_classes).to(device)
    adv_train = variant.endswith("_at")       # PGD adversarial training (Madry et al.)
    n_classical, n_quantum = count_params(model)
    named = list(model.named_parameters())
    q_params = [p for n, p in named if n.startswith("head.q")]
    s_params = [p for n, p in named if n.startswith("snp.")]     # learnable Pi only
    c_params = [p for n, p in named if not n.startswith(("head.q", "snp."))]
    groups = [{"params": c_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay}]
    if q_params:  # rotation angles: own LR, no weight decay (decay toward 0 rad is arbitrary)
        groups.append({"params": q_params, "lr": cfg.lr_quantum, "weight_decay": 0.0})
    if s_params:  # synapse gates / thresholds: no decay (it would prune synapses by itself)
        groups.append({"params": s_params, "lr": cfg.lr_snp, "weight_decay": 0.0})
    opt = torch.optim.Adam(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    ckpt = os.path.join(cfg.out_dir, "ckpt", f"{run_tag(cfg)}_{dataset}_{variant}_s{seed}.pt")
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)

    best_val, best_epoch, bad, history = -1.0, 0, 0, []
    best_vl_at_best, best_acc_seen, best_loss_seen = float("inf"), -1.0, float("inf")
    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tl, tc, tn = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            if adv_train:
                x = pgd_attack(model, x, y, cfg.at_eps, cfg.at_steps)
            out = model(x)
            loss = F.cross_entropy(out, y)
            if model.last_rates is not None and cfg.rate_reg > 0:
                # penalise only neurons whose batch-mean rate falls below the floor
                r = model.last_rates.mean(0)
                loss = loss + cfg.rate_reg * F.relu(cfg.rate_floor - r).pow(2).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if hasattr(model.snp, "project"):
                model.snp.project()
            tl += loss.item() * y.numel()
            tc += (out.argmax(1) == y).sum().item()
            tn += y.numel()
        sched.step()
        vl, va = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": tl / tn, "train_acc": tc / tn,
                        "val_loss": vl, "val_acc": va})
        print(f"  [{run_tag(cfg)}|{dataset}|{variant}|s{seed}] ep {epoch:02d} "
              f"train {tl/tn:.4f}/{tc/tn:.4f}  val {vl:.4f}/{va:.4f}", flush=True)
        # checkpoint: best val accuracy (ties -> lower val loss)
        if va > best_val or (va == best_val and vl < best_vl_at_best):
            best_val, best_vl_at_best, best_epoch = va, vl, epoch
            torch.save(model.state_dict(), ckpt)
        # patience: reset if EITHER accuracy or loss improves (accuracy can sit
        # flat for several epochs while the loss is still falling)
        if va > best_acc_seen or vl < best_loss_seen:
            bad = 0
        else:
            bad += 1
        best_acc_seen, best_loss_seen = max(best_acc_seen, va), min(best_loss_seen, vl)
        if bad >= cfg.patience:
            print("  early stop")
            break
    train_time = time.time() - t0

    model.load_state_dict(torch.load(ckpt, map_location=device))
    if model.snp is not None:
        model.snp.reset_stats()
    test_loss, test_acc = evaluate(model, test_loader, device)
    snp_stats = {}
    if model.snp is not None:
        s = model.snp.stats
        snp_stats = {"snp_firing_per_img": s["firing"] / s["images"],
                     "snp_forgetting_per_img": s["forgetting"] / s["images"],
                     "snp_steps_per_img": s["steps_sum"] / s["images"]}
    if hasattr(model.snp, "summary"):   # learnable Pi: record the system that was learned
        snp_stats.update(model.snp.summary())
        d = os.path.join(cfg.out_dir, "learned_snp")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"{run_tag(cfg)}_{dataset}_{variant}_s{seed}.txt"), "w") as f:
            f.write(model.snp.system.describe() + "\n")
    verified = verify_snp_fidelity(model, test_loader, device, cfg.verify_images)

    row = {"task": run_tag(cfg), "dataset": dataset, "variant": variant, "seed": seed,
           "best_val_acc": best_val, "best_epoch": best_epoch,
           "test_acc": test_acc, "test_loss": test_loss,
           "params_classical": n_classical, "params_quantum": n_quantum,
           "train_time_s": round(train_time, 1), "snp_reference_verified": verified,
           **snp_stats}
    with open(os.path.join(cfg.out_dir, "history",
                           f"{run_tag(cfg)}_{dataset}_{variant}_s{seed}.json"), "w") as f:
        json.dump(history, f, indent=1)
    return row



# =============================================================================
# 11. SN P self-tests, aggregation, grid runner, report
# =============================================================================


def self_tests(cfg: Config):
    sysm = build_default_snp(cfg.n_features, cfg.n_qubits, cfg.T)
    rng = np.random.default_rng(0)
    batch = rng.integers(0, cfg.T + 1, size=(256, cfg.n_features))
    fast, _ = sysm.run(torch.tensor(batch))
    for row, f in zip(batch.tolist(), fast.tolist()):
        assert sysm.run_reference(row) == f, "engine != reference"
    # closed form for this topology: tau_j emits floor(sum_i floor(n_i/c_i) / 2)
    thr = [1 + (i % 3) for i in range(cfg.n_features)]
    for row, f in zip(batch.tolist(), fast.tolist()):
        exp = [sum(row[p] // thr[p] for p in sysm.pre[o]) // 2 for o in sysm.output_ids]
        assert exp == f, "closed form mismatch"
    # single input neuron, c = 3: n=8 -> fires twice, forgets a^2
    s1 = FormalSNPSystem([[firing(3), forgetting(1), forgetting(2)], []], [(0, 1)],
                         [0], [0], input_max=20)
    env, st = s1.run(torch.tensor([[8]]))
    assert env.item() == 2 and st["forgetting"] == 1
    # STE gradient flows
    layer = SNPLayer(sysm, cfg.T)
    x = torch.randint(0, cfg.T + 1, (4, cfg.n_features)).float().requires_grad_()
    layer(x).sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    # learnable Pi: closed form == engine == regex reference for random systems; STE reaches
    # the synapse gates and both threshold vectors
    for trial in range(3):
        torch.manual_seed(100 + trial)
        lay = LearnableSNPLayer(sysm, cfg.T, cfg.snp_c_max, cfg.snp_d_max)
        if trial:  # trial 0 = the fixed-Pi initialisation
            with torch.no_grad():
                lay.S.uniform_(-1, 1)
                lay.c_raw.uniform_(0.51, cfg.snp_c_max + 0.49)
                lay.d_raw.uniform_(0.51, cfg.snp_d_max + 0.49)
        xb = torch.randint(0, cfg.T + 1, (48, cfg.n_features)).float()
        lay.eval()
        z = lay(xb)                                   # asserts closed form == engine inside
        env, _ = lay.system.run(xb)
        for row, f in zip(xb.long().tolist(), env.tolist()):
            assert lay.system.run_reference(row) == f, "learnable Pi: engine != reference"
        assert z.min() >= 0 and z.max() <= 1
        if trial == 0:
            assert torch.equal(env, sysm.run(xb)[0]), "learnable Pi must start at the fixed Pi"
        lay.train()
        lay(xb.requires_grad_()).sum().backward()
        for g in (xb.grad, lay.S.grad, lay.c_raw.grad, lay.d_raw.grad):
            assert g is not None and g.abs().sum() > 0
    print("SN P self-tests passed (engine == regex reference on 256 random configurations).")
    return sysm


def summarise(rows: List[Dict], out_dir: str, tag: str = "multiclass"):
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, f"runs_{tag}.csv"), index=False)
    agg = (df.groupby(["dataset", "variant"])
             .agg(test_acc_mean=("test_acc", "mean"), test_acc_std=("test_acc", "std"),
                  n_seeds=("seed", "nunique"),
                  params_classical=("params_classical", "first"),
                  params_quantum=("params_quantum", "first"),
                  train_time_s=("train_time_s", "mean"))
             .reset_index())
    agg["test_acc_mean"] *= 100
    agg["test_acc_std"] *= 100
    agg.to_csv(os.path.join(out_dir, f"summary_{tag}.csv"), index=False)
    print(f"\n=== Summary [{tag}] (test accuracy %, mean ± std over seeds) ===")
    for _, r in agg.iterrows():
        print(f"{r.dataset:13s} {r.variant:18s} {r.test_acc_mean:6.2f} ± "
              f"{(0 if math.isnan(r.test_acc_std) else r.test_acc_std):4.2f}  "
              f"(n={r.n_seeds}, params C/Q = {r.params_classical}/{r.params_quantum})")

    # paired comparison of 'full' against each ablation (same seeds)
    try:
        from scipy.stats import ttest_rel
    except ImportError:
        ttest_rel = None
    lines = []
    for ds in df.dataset.unique():
        d = df[df.dataset == ds].pivot(index="seed", columns="variant", values="test_acc")
        if "full" not in d:
            continue
        for v in d.columns:
            if v == "full":
                continue
            pair = d[["full", v]].dropna()
            if len(pair) < 2:
                continue
            diff = (pair["full"] - pair[v]).mean() * 100
            p = ttest_rel(pair["full"], pair[v]).pvalue if ttest_rel else float("nan")
            lines.append(f"{ds:13s} full - {v:18s} = {diff:+.2f} pp  (paired t, n={len(pair)}, p={p:.3g})")
    if lines:
        print("\n=== Paired differences vs. full ===")
        print("\n".join(lines))
        with open(os.path.join(out_dir, f"paired_tests_{tag}.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")


def run_grid(cfg: Config):
    os.makedirs(os.path.join(cfg.out_dir, "history"), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | torch {torch.__version__} | "
          f"pennylane {qml.__version__ if qml else 'n/a'}")
    print(json.dumps(asdict(cfg), indent=1))

    system = self_tests(cfg)
    spec = system.describe()
    print("\nFormal SN P system:\n" + spec)
    with open(os.path.join(cfg.out_dir, "snp_system.txt"), "w") as f:
        f.write(spec + "\n")

    runs_path = os.path.join(cfg.out_dir, "runs.jsonl")
    done = {}
    if os.path.exists(runs_path):  # resume across Kaggle sessions
        for line in open(runs_path):
            r = json.loads(line)
            done[(r.get("task", "multiclass"), r["dataset"], r["variant"], r["seed"])] = r

    for ds, var, seed in itertools.product(cfg.datasets, cfg.variants, cfg.seeds):
        if (run_tag(cfg), ds, var, seed) in done:
            print(f"skip {ds}/{var}/s{seed} (done)")
            continue
        print(f"\n>>> {ds} | {var} | seed {seed}")
        row = train_one(ds, var, seed, cfg, device)
        print("  result:", {k: row[k] for k in ("test_acc", "best_val_acc", "train_time_s")})
        with open(runs_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        done[(run_tag(cfg), ds, var, seed)] = row

    summarise([r for r in done.values() if r.get("task", "multiclass") == run_tag(cfg)],
              cfg.out_dir, tag=run_tag(cfg))


ORDER = ["full", "full_qcnn", "no_snp", "no_vqc", "classical_matched", "learn_full",
         "learn_no_vqc", "snn_readout", "lif_readout", "ann_lenet", "ann_bottleneck",
         "ann_lenet_at"]


def report(out: str):
    import glob
    import matplotlib
    import matplotlib.pyplot as plt
    import pandas as pd

    for f in sorted(glob.glob(os.path.join(out, "summary_*.csv"))):
        print("\n" + os.path.basename(f))
        print(pd.read_csv(f).round(2).to_string(index=False))
    for f in sorted(glob.glob(os.path.join(out, "paired_tests_*.txt"))):
        print("\n" + os.path.basename(f))
        print(open(f).read())

    def plot_summary(tag):
        path = os.path.join(out, f"summary_{tag}.csv")
        if not os.path.exists(path):
            return
        df = pd.read_csv(path)
        dsets = list(df.dataset.unique())
        fig, axes = plt.subplots(1, len(dsets), figsize=(7 * len(dsets), 4), squeeze=False)
        for ax, ds in zip(axes[0], dsets):
            d = df[df.dataset == ds].set_index("variant").reindex(
                [v for v in ORDER if v in set(df.variant)])
            ax.bar(d.index, d.test_acc_mean, yerr=d.test_acc_std.fillna(0), capsize=4, color="#4C72B0")
            ax.set_ylim(max(0, d.test_acc_mean.min() - 5), 100)
            ax.set_title(f"{ds} [{tag}]")
            ax.set_ylabel("test accuracy (%)")
            ax.tick_params(axis="x", rotation=45)
            for i, v in enumerate(d.test_acc_mean):
                ax.text(i, v + 0.3, f"{v:.2f}", ha="center", fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(out, f"summary_{tag}.png"), dpi=150)
        plt.close(fig)

    def plot_curves(tag, dataset, seed=0):
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        found = False
        for v in ORDER:
            f = os.path.join(out, "history", f"{tag}_{dataset}_{v}_s{seed}.json")
            if not os.path.exists(f):
                continue
            found = True
            h = pd.DataFrame(json.load(open(f)))
            ax[0].plot(h.epoch, h.val_acc * 100, marker="o", ms=3, label=v)
            ax[1].plot(h.epoch, h.val_loss, marker="o", ms=3, label=v)
        if found:
            ax[0].set_ylabel("val accuracy (%)")
            ax[1].set_ylabel("val loss")
            for a in ax:
                a.set_xlabel("epoch")
                a.grid(alpha=.3)
            ax[0].legend(fontsize=8)
            fig.suptitle(f"{dataset} [{tag}] seed {seed}")
            plt.tight_layout()
            plt.savefig(os.path.join(out, f"curves_{tag}_{dataset}_s{seed}.png"), dpi=150)
        plt.close(fig)

    for tag in ("multiclass", "binary", "binary_noise50"):
        plot_summary(tag)
    for tag, ds in [("multiclass", "MNIST"), ("multiclass", "FashionMNIST"), ("binary", "MNIST")]:
        plot_curves(tag, ds)

    runs_path = os.path.join(out, "runs.jsonl")
    if os.path.exists(runs_path):
        runs = pd.read_json(runs_path, lines=True)
        cols = ["task", "dataset", "variant", "seed", "test_acc", "snp_firing_per_img",
                "snp_forgetting_per_img", "snp_steps_per_img", "snp_reference_verified",
                "snp_n_syn", "snp_syn_changed", "snp_c", "snp_d"]
        if "snp_firing_per_img" in runs:
            print("\nSN P activity per test image")
            print(runs[[c for c in cols if c in runs]]
                  .dropna(subset=["snp_firing_per_img"]).round(3).to_string(index=False))
    snp_txt = os.path.join(out, "snp_system.txt")
    if os.path.exists(snp_txt):
        print("\n" + open(snp_txt).read())

    # approximate values read from Chen et al. (2022) Fig. 10 (QSNN curves at epoch 50)
    chen2022 = pd.DataFrame([
        ("binary", "MNIST", 0.99), ("binary_noise50", "MNIST", 0.98),
        ("binary", "FashionMNIST", 0.91), ("binary_noise50", "FashionMNIST", 0.92),
    ], columns=["task", "dataset", "chen2022_qsnn_approx"])
    rows = []
    for tag in ("binary", "binary_noise50"):
        p = os.path.join(out, f"summary_{tag}.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            d["task"] = tag
            rows.append(d)
    if rows:
        piv = pd.concat(rows).pivot_table(index=["task", "dataset"], columns="variant",
                                          values="test_acc_mean") / 100
        print("\nOurs vs. Chen et al. (2022), approximate (figure read-off):")
        print(chen2022.set_index(["task", "dataset"]).join(piv).round(4).to_string())



# =============================================================================
# 12. Neurocomputing add-ons
# =============================================================================


# =============================================================================
# Neurocomputing add-ons for snp_vqc_local.ipynb
# Paste as ONE new cell after section 11 (after `report`), or `%run` it.
# Relies on notebook globals: Config, Model, ClassicLeNet, SNPNeuron, get_loaders,
# train_one, run_grid, make_config, run_tag, set_seed, RUN, DATASETS, BINARY_PAIRS.
#
# Adds:
#   A. ann_bottleneck  - LeNet with the same 16 -> 8 bottleneck as the SN P path
#   B. Low-data regime - train_frac in {0.01, 0.05, 0.10}
#   C. Robustness v2   - corruptions; FGSM / PGD-50 with restarts on the full test set,
#                        eps up to 0.3, transfer from ANN and spiking surrogates, AutoAttack
#   D. Cost            - params, MACs, SOPs, spikes, 45 nm energy estimate
#   E. Noisy VQC v2    - gate-level depolarizing + readout noise, per-image shots
#   F. Statistics      - Friedman + Wilcoxon/Holm, Critical-difference ranks
#   G. Component tests - paired effect of each added component (CI, d_z, Holm)
#   + ann_lenet_at / ann_bottleneck_at (PGD adversarial training)
# =============================================================================
import glob
import json
import math
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# A. Bottleneck-matched classical baseline
# ---------------------------------------------------------------------------
class BottleneckLeNet(nn.Module):
    """LeNet-5 -> 16 -> 8 -> classes: same width bottleneck as encoder->Pi->head."""

    def __init__(self, in_ch: int, n_classes: int = 10, n_feat: int = 16, n_mid: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 6, 5), nn.Tanh(), nn.AvgPool2d(2),
            nn.Conv2d(6, 16, 5), nn.Tanh(), nn.AvgPool2d(2),
            nn.Conv2d(16, 120, 5), nn.Tanh(), nn.Flatten(),
            nn.Linear(120, 84), nn.Tanh(),
            nn.Linear(84, n_feat), nn.Tanh(),
            nn.Linear(n_feat, n_mid), nn.Tanh(),
            nn.Linear(n_mid, n_classes))

    def forward(self, x):
        return self.net(x)


if not hasattr(Model, "_orig_init"):
    Model._orig_init = Model.__init__


def _model_init(self, variant, in_ch, cfg, n_classes=10):
    # "<ann>_at" = same network, PGD adversarial training (handled in train_one)
    base = variant[:-3] if variant.endswith("_at") else variant
    if variant in ("ann_bottleneck", "ann_bottleneck_at", "ann_lenet_at"):
        nn.Module.__init__(self)
        self.variant = "ann_lenet"          # reuse the ANN forward path
        self.snp, self.T, self.last_rates = None, cfg.T, None
        self.body = (BottleneckLeNet(in_ch, n_classes, cfg.n_features, cfg.n_qubits)
                     if base == "ann_bottleneck" else ClassicLeNet(in_ch, n_classes))
        return
    Model._orig_init(self, variant, in_ch, cfg, n_classes)


Model.__init__ = _model_init

# ---------------------------------------------------------------------------
# B. Low-data regime (stratification not needed: random subset, seeded)
# ---------------------------------------------------------------------------
TRAIN_FRAC = 1.0
if "_orig_get_loaders" not in globals():
    _orig_get_loaders = get_loaders
    _orig_run_tag = run_tag


def get_loaders(name, cfg, seed):  # noqa: F811  (shadows notebook version)
    tr, va, te, in_ch, nc = _orig_get_loaders(name, cfg, seed)
    if TRAIN_FRAC < 1.0:
        ds = tr.dataset
        n = max(100, int(round(TRAIN_FRAC * len(ds))))
        idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:n]
        g = torch.Generator().manual_seed(seed)
        tr = torch.utils.data.DataLoader(
            torch.utils.data.Subset(ds, idx.tolist()), batch_size=cfg.batch_size,
            shuffle=True, generator=g, num_workers=cfg.num_workers,
            pin_memory=torch.cuda.is_available())
    return tr, va, te, in_ch, nc


def run_tag(cfg):  # noqa: F811
    t = _orig_run_tag(cfg)
    return t + (f"_frac{int(round(TRAIN_FRAC * 100))}" if TRAIN_FRAC < 1.0 else "")


def run_low_data(fracs=(0.01, 0.05, 0.10), datasets=("MNIST", "FashionMNIST"),
                 variants=("full", "no_vqc", "classical_matched", "snn_readout",
                           "ann_lenet", "ann_bottleneck"), seeds=(0, 1, 2), epochs=30):
    global TRAIN_FRAC
    try:
        for f in fracs:
            TRAIN_FRAC = f
            run_grid(make_config(task="multiclass", datasets=datasets, variants=variants,
                                 seeds=seeds, epochs=epochs, patience=8))
    finally:
        TRAIN_FRAC = 1.0

# ---------------------------------------------------------------------------
# C. Robustness: corruptions + adversarial (on saved best checkpoints)
# ---------------------------------------------------------------------------
def _corrupt(x, kind, level, g):
    if level == 0:
        return x
    if kind == "gaussian":
        return (x + level * torch.randn(x.shape, generator=g)).clamp(0, 1)
    if kind == "saltpepper":
        m = torch.rand(x.shape, generator=g)
        x = x.clone()
        x[m < level / 2] = 0.0
        x[m > 1 - level / 2] = 1.0
        return x
    if kind == "uniform":                       # same model as the training-noise condition
        return (x + level * torch.rand(x.shape, generator=g)).clamp(max=1.0)
    raise ValueError(kind)


_attack = pgd_attack   # defined next to train_one (also used for adversarial training)


def load_trained(dataset, variant, seed, cfg, device):
    _, _, test_loader, in_ch, n_classes = get_loaders(dataset, cfg, seed)
    model = Model(variant, in_ch, cfg, n_classes).to(device)
    ckpt = os.path.join(cfg.out_dir, "ckpt", f"{run_tag(cfg)}_{dataset}_{variant}_s{seed}.pt")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    return model, test_loader


ROB_VARIANTS = ("full", "full_qcnn", "no_snp", "no_vqc", "classical_matched", "snn_readout",
                "lif_readout", "learn_full", "learn_no_vqc",
                "ann_lenet", "ann_bottleneck", "ann_lenet_at")


def robustness(cfg=None, datasets=("MNIST", "FashionMNIST"), variants=ROB_VARIANTS,
               seeds=(0, 1, 2, 3, 4),
               corruptions={"gaussian": (0, .1, .2, .3, .5),
                            "saltpepper": (0, .05, .1, .2, .3),
                            "uniform": (0, .25, .5, .75, 1.0)},
               adv_eps=(0, 0.02, 0.05, 0.1, 0.2, 0.3), pgd_steps=50, restarts=2,
               n_adv=None, adv_bs=256, transfer_from=("ann_lenet", "snn_readout"),
               out_name="robustness_v2.csv"):
    """v2 protocol (results go to a NEW file; the old robustness.csv is left untouched).

    * adversarial accuracy on the FULL test set by default (n_adv=None), PGD-50 with
      random restarts (a sample is robust only if it survives every restart)
    * eps up to 0.3: a sound attack must drive every model to ~0 % there. If a
      spiking model keeps high white-box accuracy at eps = 0.3 the STE gradient is
      masked, and the white-box rows are not evidence of robustness.
    * black-box transfer from an ANN *and* from a spiking surrogate (snn_readout),
      because ANN -> SNN transfer alone is a weak attack
    * ann_lenet_at (PGD adversarial training) is the baseline a robustness claim must
      be compared with; lif_readout separates 'SN P neuron' from 'any spiking neuron'
    White-box FGSM/PGD use the STE gradient through Pi (BPDA). Use autoattack_eval()
    for APGD-CE / APGD-T / Square on top of this.
    """
    cfg = cfg or make_config(task="multiclass")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transfer_from = (transfer_from,) if isinstance(transfer_from, str) else tuple(transfer_from or ())
    out = os.path.join(cfg.out_dir, out_name)
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    done = {(r["dataset"], r["variant"], r["seed"]) for r in rows}
    for ds in datasets:
        for v in variants:
            for s in seeds:
                if (ds, v, s) in done:
                    continue
                try:
                    model, loader = load_trained(ds, v, s, cfg, device)
                except FileNotFoundError:
                    print(f"  no checkpoint for {ds}/{v}/s{s}, skipped")
                    continue
                print(f">>> robustness {ds}/{v}/s{s}", flush=True)
                new = []
                for kind, levels in corruptions.items():
                    for lv in levels:
                        g = torch.Generator().manual_seed(1234)
                        c = n = 0
                        with torch.no_grad():
                            for x, y in loader:
                                x = _corrupt(x, kind, lv, g).to(device)
                                c += (model(x).argmax(1).cpu() == y).sum().item()
                                n += y.numel()
                        new.append(dict(dataset=ds, variant=v, seed=s, attack=kind,
                                        level=lv, acc=c / n, n=n))
                attacks = [("fgsm", 1, 1, model), (f"pgd{pgd_steps}", pgd_steps, restarts, model)]
                for src_name in transfer_from:
                    if v == src_name:
                        continue
                    try:
                        src, _ = load_trained(ds, src_name, s, cfg, device)
                    except FileNotFoundError:
                        continue
                    attacks.append((f"transfer[{src_name}]", pgd_steps, 1, src))
                adv_loader = torch.utils.data.DataLoader(loader.dataset, batch_size=adv_bs,
                                                         shuffle=False)
                for atk, steps, rst, src_model in attacks:
                    for eps in adv_eps:
                        torch.manual_seed(1234)
                        c = n = 0
                        for x, y in adv_loader:
                            x, y = x.to(device), y.to(device)
                            xa = pgd_attack(src_model, x, y, eps, steps, restarts=rst)
                            with torch.no_grad():
                                c += (model(xa).argmax(1) == y).sum().item()
                            n += y.numel()
                            if n_adv and n >= n_adv:
                                break
                        new.append(dict(dataset=ds, variant=v, seed=s, attack=atk,
                                        level=eps, acc=c / n, n=n))
                rows += new
                pd.DataFrame(rows).to_csv(out, index=False)   # checkpoint after each model
    df = pd.DataFrame(rows)
    if df.empty:
        print("no robustness results (no checkpoints found)")
        return df, df
    stem = os.path.splitext(out_name)[0]
    summ = (df.groupby(["dataset", "attack", "level", "variant"]).acc
              .agg(["mean", "std"]).mul(100).round(2).reset_index())
    summ.to_csv(os.path.join(cfg.out_dir, f"{stem}_summary.csv"), index=False)
    # area under the accuracy-vs-level curve, normalised: one robustness number per model
    def _nauc(d):
        d = d.sort_values("level")
        lv, ac = d.level.to_numpy(float), d.acc.to_numpy(float)
        span = lv[-1] - lv[0]
        return float(ac.mean()) if span == 0 else \
            float(((ac[1:] + ac[:-1]) / 2 * np.diff(lv)).sum() / span)

    keys = ["dataset", "attack", "variant", "seed"]
    auc = pd.DataFrame([dict(zip(keys, k), nauc=_nauc(g)) for k, g in df.groupby(keys)])
    auc = (auc.groupby(["dataset", "attack", "variant"]).nauc
              .agg(["mean", "std"]).mul(100).round(2))
    auc.to_csv(os.path.join(cfg.out_dir, f"{stem}_auc.csv"))
    print(auc.to_string())
    # gradient-masking check: white-box PGD accuracy at the largest eps should be ~0
    top = max(adv_eps)
    wb = summ[(summ.attack == f"pgd{pgd_steps}") & (summ.level == top)]
    print(f"\nSanity check - white-box PGD-{pgd_steps} accuracy at eps = {top} (should be ~0):")
    print(wb[["dataset", "variant", "mean", "std"]].to_string(index=False))
    return summ, auc


def autoattack_eval(cfg=None, datasets=("MNIST", "FashionMNIST"),
                    variants=("full", "no_vqc", "snn_readout", "lif_readout", "learn_no_vqc",
                              "ann_lenet", "ann_lenet_at"),
                    seeds=(0, 1, 2), eps=0.1, n=1000, bs=250,
                    attacks=("apgd-ce", "apgd-t", "square"), square_queries=2000,
                    n_target_classes=3, out_name="autoattack.csv"):
    """AutoAttack (Croce & Hein, ICML 2020) components, each run on all n test points.
    Needs:  pip install git+https://github.com/fra31/auto-attack
    'square' is score-based (no gradients): if it beats the gradient attacks on a
    spiking model, the white-box numbers were inflated by gradient masking.
    'worst_case' = accuracy on points that survive every listed attack.
    FAB is left out: it needs input Jacobians and is very slow through the VQC."""
    try:
        from autoattack import AutoAttack
    except ImportError as e:
        raise ImportError("pip install git+https://github.com/fra31/auto-attack") from e
    cfg = cfg or make_config(task="multiclass")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = os.path.join(cfg.out_dir, out_name)
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    done = {(r["dataset"], r["variant"], r["seed"], r["eps"]) for r in rows}
    for ds in datasets:
        for v in variants:
            for s in seeds:
                if (ds, v, s, eps) in done:
                    continue
                try:
                    model, loader = load_trained(ds, v, s, cfg, device)
                except FileNotFoundError:
                    print(f"  no checkpoint for {ds}/{v}/s{s}, skipped")
                    continue
                xs, ys = [], []
                for x, y in loader:
                    xs.append(x)
                    ys.append(torch.as_tensor(y))
                    if sum(len(t) for t in xs) >= n:
                        break
                xs, ys = torch.cat(xs)[:n].to(device), torch.cat(ys)[:n].to(device)
                adv = AutoAttack(model, norm="Linf", eps=eps, version="custom",
                                 attacks_to_run=list(attacks), device=device, verbose=False)
                adv.apgd.n_restarts = 1
                adv.apgd_targeted.n_restarts = 1
                adv.apgd_targeted.n_target_classes = n_target_classes
                adv.square.n_queries = square_queries
                print(f">>> autoattack {ds}/{v}/s{s} eps={eps}", flush=True)
                with torch.no_grad():
                    clean = torch.cat([model(xs[i:i + bs]).argmax(1) == ys[i:i + bs]
                                       for i in range(0, len(xs), bs)])
                robust = clean.clone()
                row = dict(dataset=ds, variant=v, seed=s, eps=eps, n=len(xs),
                           clean=clean.float().mean().item())
                for name, xa in adv.run_standard_evaluation_individual(xs, ys, bs=bs).items():
                    with torch.no_grad():
                        ok = torch.cat([model(xa[i:i + bs].to(device)).argmax(1) == ys[i:i + bs]
                                        for i in range(0, len(xs), bs)])
                    row[name] = ok.float().mean().item()
                    robust &= ok
                row["worst_case"] = robust.float().mean().item()
                rows.append(row)
                pd.DataFrame(rows).to_csv(out, index=False)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    cols = [c for c in df.columns if c not in ("dataset", "variant", "seed", "eps", "n")]
    summ = df.groupby(["dataset", "eps", "variant"])[cols].agg(["mean", "std"]).mul(100).round(2)
    summ.to_csv(os.path.join(cfg.out_dir, os.path.splitext(out_name)[0] + "_summary.csv"))
    print(summ.to_string())
    return summ

# ---------------------------------------------------------------------------
# D. Computational cost: MACs, SOPs, spikes, energy (Horowitz 2014, 45 nm)
# ---------------------------------------------------------------------------
E_MAC, E_AC = 4.6e-12, 0.9e-12   # J per 32-bit FP MAC / AC


def _layer_macs(model, x):
    """Dense MACs per image for every Conv2d/Linear (single forward)."""
    macs = {}

    def hook(name):
        def f(m, i, o):
            per = (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1] \
                if isinstance(m, nn.Conv2d) else m.in_features
            macs[name] = macs.get(name, 0) + o[0].numel() * per
        return f

    hs = [m.register_forward_hook(hook(n)) for n, m in model.named_modules()
          if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model(x[:1])
    for h in hs:
        h.remove()
    return macs


def cost_table(cfg=None, datasets=("MNIST", "FashionMNIST"), seed=0, n_images=512):
    cfg = cfg or make_config(task="multiclass")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for ds in datasets:
        for v in ("full", "full_qcnn", "no_vqc", "classical_matched", "learn_full",
                  "learn_no_vqc", "snn_readout", "lif_readout", "ann_lenet", "ann_bottleneck"):
            try:
                model, loader = load_trained(ds, v, seed, cfg, device)
            except FileNotFoundError:
                continue
            x, _ = next(iter(loader))
            x = x[:n_images].to(device)
            n_params = sum(p.numel() for p in model.parameters())
            if v.startswith("ann"):
                macs = sum(_layer_macs(model, x).values())
                rows.append(dict(dataset=ds, variant=v, params=n_params, MACs=macs,
                                 SOPs=0, spikes=0, energy_nJ=macs * E_MAC * 1e9))
                continue
            enc = model.encoder
            per_t_macs = _layer_macs(enc_single_step(enc), x)      # one time step
            # spike counts per SNPNeuron layer, summed over T, averaged per image
            spk = {}
            hs = []
            for nm in ("n1", "n2", "n3", "n4", "n5"):
                def f(m, i, o, nm=nm):
                    spk[nm] = spk.get(nm, 0) + o[0].sum().item()
                hs.append(getattr(enc, nm).register_forward_hook(f))
            with torch.no_grad():
                model(x)
            for h in hs:
                h.remove()
            spk = {k: val / x.shape[0] for k, val in spk.items()}
            # fan-out of each spiking layer into the next synaptic layer
            fan = {"n1": enc.c3.out_channels * 25, "n2": enc.c5.out_channels,
                   "n3": enc.f6.out_features, "n4": enc.out.out_features, "n5": 0}
            sops = sum(spk[k] * fan[k] for k in spk)
            first = per_t_macs["c1"] * cfg.T   # analog input -> dense MACs every step
            head_macs = sum(p.numel() for n, p in model.named_parameters()
                            if n.startswith("cls") or n.startswith("head.lin"))
            energy = (first + head_macs) * E_MAC + sops * E_AC
            rows.append(dict(dataset=ds, variant=v, params=n_params,
                             MACs=first + head_macs, SOPs=round(sops),
                             spikes=round(sum(spk.values())), energy_nJ=energy * 1e9))
    df = pd.DataFrame(rows).round(2)
    df.to_csv(os.path.join(cfg.out_dir, "cost_table.csv"), index=False)
    print(df.to_string(index=False))
    print("\nNote: quantum-circuit cost is not in energy_nJ; report gate count/depth separately.")
    return df


class enc_single_step(nn.Module):
    """Wraps the encoder's synaptic layers for a one-step dense MAC count."""

    def __init__(self, enc):
        super().__init__()
        self.c1, self.s2, self.c3, self.s4 = enc.c1, enc.s2, enc.c3, enc.s4
        self.c5, self.f6, self.out = enc.c5, enc.f6, enc.out

    def forward(self, x):
        h = self.s4(self.c3(self.s2(self.c1(x))))
        return self.out(self.f6(self.c5(h).flatten(1)))


def circuit_resources(cfg=None):
    """Gate count / depth of the VQC and QCNN heads (report in the paper)."""
    import pennylane as qml
    cfg = cfg or make_config()
    rows = []
    for name, head in (("VQC", VQCHead(cfg.n_qubits, cfg.q_depth)), ("QCNN", QCNNHead(cfg.n_qubits))):
        qnode = head.q.qnode
        w = {k: torch.rand(p.shape) for k, p in head.q.named_parameters()}
        specs = qml.specs(qnode, level="device")(torch.rand(cfg.n_qubits), **w)
        res = specs["resources"]
        rows.append(dict(head=name, qubits=cfg.n_qubits, gates=res.num_gates,
                         depth=res.depth, params=sum(p.numel() for p in head.parameters()),
                         two_qubit=res.gate_sizes.get(2, 0)))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    return df

# ---------------------------------------------------------------------------
# E. VQC under finite shots + depolarizing noise (inference only)
# ---------------------------------------------------------------------------
def _noisy_sel_qnode(nq, depth, p1, p2, p_ro):
    """RY embedding + StronglyEntanglingLayers written gate by gate, with a
    depolarizing channel after EVERY gate (p1 after 1-qubit gates, p2 on both
    qubits after each CNOT) and a bit-flip readout error p_ro before measurement.
    Returns the full computational-basis distribution (density-matrix simulation).
    PennyLane reference implementation; _dm_probs is the fast equivalent."""
    import pennylane as qml
    dev = qml.device("default.mixed", wires=nq)

    @qml.qnode(dev, interface="torch", diff_method=None)
    def circ(inputs, weights):
        for k in range(nq):
            qml.RY(inputs[..., k], wires=k)
            if p1 > 0:
                qml.DepolarizingChannel(p1, wires=k)
        for l in range(depth):
            for k in range(nq):
                qml.Rot(weights[l, k, 0], weights[l, k, 1], weights[l, k, 2], wires=k)
                if p1 > 0:
                    qml.DepolarizingChannel(p1, wires=k)
            r = (l % (nq - 1)) + 1                 # StronglyEntanglingLayers default ranges
            for k in range(nq):
                a, b = k, (k + r) % nq
                qml.CNOT(wires=[a, b])
                if p2 > 0:
                    qml.DepolarizingChannel(p2, wires=a)
                    qml.DepolarizingChannel(p2, wires=b)
        if p_ro > 0:
            for k in range(nq):
                qml.BitFlip(p_ro, wires=k)
        return qml.probs(wires=range(nq))

    return circ


def _dm_probs(angles, W, p1, p2, p_ro, device="cpu", chunk=64):
    """Same circuit and noise model as _noisy_sel_qnode, as a batched torch
    density-matrix simulation (GPU-capable; PennyLane's default.mixed needs
    ~0.5-4 s per noisy circuit, which is too slow for a full test set).
    angles (U, n) embedding angles, W (depth, n, 3). Returns (U, 2^n) probabilities.
    Depolarizing(p) on one qubit: rho -> (1 - 4p/3) rho + (2p/3) I (x) Tr_k rho."""
    n, depth = angles.shape[1], W.shape[0]
    D = 2 ** n
    W = W.double()

    def u1(rho, U, k):                       # rho -> U rho U^dagger on wire k (rho: (B, D, D))
        B, L, Rr = rho.shape[0], 2 ** k, 2 ** (n - k - 1)
        eq = "bij,bljr->blir" if U.dim() == 3 else "ij,bljr->blir"
        rho = torch.einsum(eq, U, rho.reshape(B, L, 2, Rr * D)).reshape(B, D, D)
        return torch.einsum(eq, U.conj(), rho.reshape(B, D * L, 2, Rr)).reshape(B, D, D)

    idx = torch.arange(D, device=device)

    def cnot(rho, c, t):                     # basis permutation on rows and columns
        perm = idx ^ (((idx >> (n - 1 - c)) & 1) << (n - 1 - t))
        return rho[:, perm][:, :, perm]

    def depol(rho, p, k):
        if p <= 0:
            return rho
        B, L, Rr = rho.shape[0], 2 ** k, 2 ** (n - k - 1)
        v = rho.reshape(B, L, 2, Rr, L, 2, Rr)
        tr = (v[:, :, 0, :, :, 0] + v[:, :, 1, :, :, 1]) * (2 * p / 3)
        v = v * (1 - 4 * p / 3)
        v[:, :, 0, :, :, 0] += tr
        v[:, :, 1, :, :, 1] += tr
        return v.reshape(B, D, D)

    def rot(phi, theta, omega):              # qml.Rot = RZ(omega) RY(theta) RZ(phi)
        c, s = torch.cos(theta / 2), torch.sin(theta / 2)
        e = lambda x: torch.exp(1j * x)
        return torch.stack([torch.stack([e(-(phi + omega) / 2) * c, -e((phi - omega) / 2) * s]),
                            torch.stack([e(-(phi - omega) / 2) * s, e((phi + omega) / 2) * c])])

    outs = []
    for i in range(0, len(angles), chunk):
        a = angles[i:i + chunk].double().to(device)
        B = len(a)
        rho = torch.zeros(B, D, D, dtype=torch.complex128, device=device)
        rho[:, 0, 0] = 1.0
        for k in range(n):
            c, s = torch.cos(a[:, k] / 2), torch.sin(a[:, k] / 2)
            ry = torch.stack([torch.stack([c, -s], 1), torch.stack([s, c], 1)], 1).to(rho.dtype)
            rho = depol(u1(rho, ry, k), p1, k)
        for l in range(depth):
            for k in range(n):
                rho = depol(u1(rho, rot(*W[l, k]).to(device), k), p1, k)
            r = (l % (n - 1)) + 1
            for k in range(n):
                t = (k + r) % n
                rho = depol(depol(cnot(rho, k, t), p2, k), p2, t)
        P = torch.diagonal(rho, dim1=1, dim2=2).real.reshape((B,) + (2,) * n)
        if p_ro > 0:
            for k in range(n):
                P = (1 - p_ro) * P + p_ro * P.flip(1 + k)
        outs.append(P.reshape(B, D).clamp(min=0).cpu())
    P = torch.cat(outs)
    return P / P.sum(1, keepdim=True)


def noisy_vqc_eval(dataset="MNIST", variant="full", seeds=(0, 1, 2),
                   p1=(0.0, 1e-4, 3e-4, 1e-3, 3e-3), ratio_2q=10.0, ratio_ro=10.0,
                   shots=(None, 4096, 1024, 256), cfg=None):
    """Inference of a trained VQC model under hardware-like noise, FULL test set.

    Noise model per level p1: 1-qubit depolarizing p1 after every 1-qubit gate,
    p2 = ratio_2q * p1 on both qubits after every CNOT (independent single-qubit
    channels as a stand-in for a two-qubit channel), readout bit-flip ratio_ro * p1.
    p1 = 1e-4 .. 1e-3 brackets current superconducting / trapped-ion devices.
    Finite shots: each test image gets its own multinomial sample of `shots`
    bit-strings from the noisy distribution, and <Z_k> is estimated from it.
    The circuit is simulated once per UNIQUE Pi output vector (Pi outputs are
    discrete), which is what makes the full test set affordable.
    The noise-free row is asserted to reproduce the trained head exactly."""
    cfg = cfg or make_config(task="multiclass")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nq = cfg.n_qubits
    # sign[b, k] = +1 / -1 eigenvalue of Z_k on basis state b (wire 0 = most significant bit)
    bits = (torch.arange(2 ** nq).unsqueeze(1) >> torch.arange(nq - 1, -1, -1)) & 1
    sign = (1 - 2 * bits).double()
    rows = []
    for s in seeds:
        try:
            model, loader = load_trained(dataset, variant, s, cfg, device)
        except FileNotFoundError:
            print(f"  no checkpoint for {dataset}/{variant}/s{s}, skipped")
            continue
        zs, ys = [], []
        with torch.no_grad():
            for x, y in loader:
                zs.append(model.mid(model.encoder(x.to(device))).float().cpu())
                ys.append(torch.as_tensor(y))
        z, y = torch.cat(zs), torch.cat(ys)
        uniq, inv = torch.unique(z, dim=0, return_inverse=True)
        W = model.head.q.weights.detach().cpu()
        cls = lambda q: (model.logit_scale * model.cls(q.float().to(device))).argmax(1).cpu()
        with torch.no_grad():
            ref = model.head(uniq.to(device)).double().cpu()      # trained (noise-free) head
        print(f">>> noisy VQC {dataset}/{variant}/s{s}: {len(uniq)} unique circuits "
              f"for {len(z)} images", flush=True)
        for p in p1:
            lv = (p, min(ratio_2q * p, 0.75), min(ratio_ro * p, 0.5))
            with torch.no_grad():
                P = _dm_probs(math.pi * uniq, W, *lv, device=device)
                if p == max(p1) and s == seeds[0]:   # cross-check the simulator with PennyLane
                    chk = torch.stack([torch.as_tensor(_noisy_sel_qnode(nq, W.shape[0], *lv)(
                        math.pi * u, W)) for u in uniq[:2]]).double()
                    assert (chk - P[:2]).abs().max() < 1e-5, "torch simulator != default.mixed"
            if p == 0:
                err = (P @ sign - ref).abs().max().item()
                assert err < 1e-4, f"gate-level circuit != trained VQC head (max err {err:.2e})"
            torch.manual_seed(1234 + s)
            for sh in shots:
                if sh is None:
                    q = (P @ sign)[inv]
                else:
                    q = torch.cat([torch.distributions.Multinomial(sh, probs=P[inv[i:i + 2000]])
                                   .sample() for i in range(0, len(inv), 2000)]) / sh @ sign
                with torch.no_grad():
                    acc = (cls(q) == y).float().mean().item()
                rows.append(dict(dataset=dataset, variant=variant, seed=s, shots=sh or "exact",
                                 p1=p, acc=acc, n=len(y)))
                print(rows[-1])
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df.to_csv(os.path.join(cfg.out_dir, f"noisy_vqc_v2_{dataset}_{variant}.csv"), index=False)
    return (df.assign(shots=df.shots.astype(str)).groupby(["shots", "p1"]).acc
              .agg(["mean", "std"]).mul(100).round(2))

# ---------------------------------------------------------------------------
# F. Statistics: Friedman + Wilcoxon/Holm vs 'full', average ranks for CD diagram
# ---------------------------------------------------------------------------
def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - r) * p[i]))
        adj[i] = running
    return adj


def stats_report(out_dir=None, task="multiclass", ref="full"):
    from scipy.stats import friedmanchisquare, wilcoxon, ttest_rel
    out_dir = out_dir or RUN["out_dir"]
    df = pd.read_json(os.path.join(out_dir, "runs.jsonl"), lines=True)
    df = df[df.task == task]
    lines = []
    for ds in df.dataset.unique():
        piv = df[df.dataset == ds].pivot(index="seed", columns="variant",
                                         values="test_acc").dropna(axis=1)
        if piv.shape[0] < 3 or ref not in piv:
            continue
        fr = friedmanchisquare(*[piv[c] for c in piv.columns])
        ranks = piv.rank(axis=1, ascending=False).mean().sort_values()
        lines.append(f"\n[{task}] {ds}: Friedman chi2={fr.statistic:.2f}, p={fr.pvalue:.3g} "
                     f"(n_seeds={piv.shape[0]})")
        lines.append("  average rank (1 = best): " +
                     ", ".join(f"{k} {v:.2f}" for k, v in ranks.items()))
        others = [c for c in piv.columns if c != ref]
        pw = [wilcoxon(piv[ref], piv[c], zero_method="zsplit").pvalue
              if piv.shape[0] >= 6 else ttest_rel(piv[ref], piv[c]).pvalue for c in others]
        test = "Wilcoxon" if piv.shape[0] >= 6 else "paired t (n<6; Wilcoxon underpowered)"
        for c, p, pa in zip(others, pw, holm(np.nan_to_num(pw, nan=1.0))):
            d = (piv[ref] - piv[c]).mean() * 100
            lines.append(f"  {ref} - {c:18s} = {d:+.2f} pp  {test} p={p:.3g}  Holm p={pa:.3g}")
    txt = "\n".join(lines)
    with open(os.path.join(out_dir, f"stats_{task}.txt"), "w") as f:
        f.write(txt)
    print(txt)

# ---------------------------------------------------------------------------
# G. Component tests: does each added component help?  (a - b, paired over seeds)
# ---------------------------------------------------------------------------
COMPONENT_PAIRS = [
    ("no_vqc", "snn_readout", "fixed Pi vs. direct spiking readout"),
    ("learn_no_vqc", "snn_readout", "learnable Pi vs. direct spiking readout"),
    ("learn_no_vqc", "no_vqc", "learning Pi vs. fixed Pi"),
    ("full", "no_snp", "Pi rules vs. rule-free receptive-field sum (VQC head)"),
    ("full", "no_vqc", "VQC head on fixed Pi"),
    ("full", "classical_matched", "VQC vs. parameter-matched classical head"),
    ("learn_full", "learn_no_vqc", "VQC head on learnable Pi"),
    ("full_qcnn", "full", "QCNN head vs. VQC head"),
    ("snn_readout", "lif_readout", "non-leaky SN P neuron vs. leaky LIF neuron"),
    ("snn_readout", "ann_bottleneck", "spiking encoder vs. ANN, same bottleneck"),
]


def component_tests(out_dir=None, task="multiclass", pairs=COMPONENT_PAIRS):
    """Paired difference a - b in test accuracy (pp) over the common seeds, with a
    95 % t confidence interval, Cohen's d_z, Wilcoxon signed-rank (n >= 6, else
    paired t) and Holm correction across the pairs of each dataset. A component
    'helps' only if the interval is above 0 after correction; an interval that
    contains 0 and is narrow is evidence that it adds nothing."""
    from scipy import stats as st
    out_dir = out_dir or RUN["out_dir"]
    df = pd.read_json(os.path.join(out_dir, "runs.jsonl"), lines=True)
    df = df[df.task == task]
    rows = []
    for ds in df.dataset.unique():
        piv = df[df.dataset == ds].pivot(index="seed", columns="variant", values="test_acc")
        block = []
        for a, b, what in pairs:
            if a not in piv or b not in piv:
                continue
            d = (piv[a] - piv[b]).dropna().to_numpy() * 100
            if len(d) < 3:
                continue
            m, sd = d.mean(), d.std(ddof=1)
            half = st.t.ppf(0.975, len(d) - 1) * sd / math.sqrt(len(d))
            if sd == 0:
                p = 1.0 if m == 0 else 0.0
            elif len(d) >= 6:
                p = st.wilcoxon(d, zero_method="zsplit").pvalue
            else:
                p = st.ttest_1samp(d, 0.0).pvalue
            block.append(dict(dataset=ds, a=a, b=b, question=what, n=len(d), diff_pp=m,
                              ci_lo=m - half, ci_hi=m + half,
                              d_z=m / sd if sd > 0 else float("nan"), p=p))
        for r, pa in zip(block, holm([r["p"] for r in block]) if block else []):
            r["p_holm"] = pa
            r["verdict"] = ("helps" if pa < 0.05 and r["diff_pp"] > 0 else
                            "hurts" if pa < 0.05 and r["diff_pp"] < 0 else "no effect detected")
        rows += block
    res = pd.DataFrame(rows)
    if res.empty:
        print("component_tests: no comparable variants yet")
        return res
    res.to_csv(os.path.join(out_dir, f"component_tests_{task}.csv"), index=False)
    print(res.round(4).to_string(index=False))
    return res


# KMNIST support
DATASETS.setdefault("KMNIST", (torchvision.datasets.KMNIST, 1, True))
print("Neurocomputing add-ons loaded.")


# =============================================================================
# N10-N12 add-ons: T sweep, VQC input-rescaling, VQC angle diagnostics
# Relies on notebook globals: Config, Model, run_grid, make_config, run_tag,
# load_trained, component_tests, holm, RUN, SEEDS (N1), pd / np / torch / nn.
# Safe to re-run: the Model patch is installed only once.
# =============================================================================
import glob
import json
import math
import os
import shutil

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

SEEDS = globals().get("SEEDS", tuple(range(10)))

# Folders that already hold FashionMNIST / MNIST runs at a given T (same Config otherwise).
# T = 15 is the Config default used by N1/N2b; T = 25 is N8b.
EXISTING_T_DIRS = {15: RUN["out_dir"], 25: os.path.join(RUN["out_dir"], "main_T25")}


def _import_runs(src_dir, dst_dir, datasets, variants, seeds, task="multiclass"):
    """Copy finished runs (runs.jsonl rows + checkpoints + histories) from src_dir into
    dst_dir so run_grid skips them. Only rows that match task/dataset/variant/seed and
    are not already in dst_dir are copied. Returns the number of runs imported."""
    src = os.path.join(src_dir, "runs.jsonl")
    if not os.path.exists(src) or os.path.abspath(src_dir) == os.path.abspath(dst_dir):
        return 0
    os.makedirs(os.path.join(dst_dir, "ckpt"), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, "history"), exist_ok=True)
    dst = os.path.join(dst_dir, "runs.jsonl")
    have = set()
    if os.path.exists(dst):
        for line in open(dst):
            r = json.loads(line)
            have.add((r.get("task", "multiclass"), r["dataset"], r["variant"], r["seed"]))
    rows = {}
    for line in open(src):
        r = json.loads(line)
        key = (r.get("task", "multiclass"), r["dataset"], r["variant"], r["seed"])
        if (key[0] == task and key[1] in datasets and key[2] in variants
                and key[3] in seeds and key not in have):
            rows[key] = r          # last row wins (restarted runs)
    with open(dst, "a") as f:
        for key, r in rows.items():
            f.write(json.dumps(r) + "\n")
            stem = f"{key[0]}_{key[1]}_{key[2]}_s{key[3]}"
            for sub, ext in (("ckpt", ".pt"), ("history", ".json")):
                p = os.path.join(src_dir, sub, stem + ext)
                if os.path.exists(p):
                    shutil.copy2(p, os.path.join(dst_dir, sub, stem + ext))
    return len(rows)


def _load_runs(out_dir, task="multiclass"):
    p = os.path.join(out_dir, "runs.jsonl")
    if not os.path.exists(p):
        return pd.DataFrame()
    df = pd.read_json(p, lines=True)
    df = df[df.task == task]
    # keep the last row per run (restarts)
    return df.drop_duplicates(["dataset", "variant", "seed"], keep="last")


def _paired(piv, a, b):
    """Paired a - b in pp over common seeds: mean, 95 % t-CI, d_z, n, per-seed diffs."""
    from scipy import stats as st
    if a not in piv or b not in piv:
        return None
    d = (piv[a] - piv[b]).dropna().to_numpy() * 100
    if len(d) < 2:
        return None
    m, sd = d.mean(), d.std(ddof=1)
    half = st.t.ppf(0.975, len(d) - 1) * sd / math.sqrt(len(d))
    return dict(diff_pp=m, ci_lo=m - half, ci_hi=m + half,
                d_z=m / sd if sd > 0 else float("nan"), n=len(d), d=d)


# ---------------------------------------------------------------------------
# N10. T sweep
# ---------------------------------------------------------------------------
TSWEEP_VARIANTS = ("ann_bottleneck", "snn_readout", "no_vqc", "learn_no_vqc",
                   "classical_matched", "full")

# Paired effects tracked across T: (name, a, b)  ->  a - b
TSWEEP_EFFECTS = [
    ("encoder gap (snn_readout - ann_bottleneck)", "snn_readout", "ann_bottleneck"),
    ("fixed Pi benefit (no_vqc - snn_readout)", "no_vqc", "snn_readout"),
    ("learnable Pi benefit (learn_no_vqc - snn_readout)", "learn_no_vqc", "snn_readout"),
    ("VQC vs matched classical (full - classical_matched)", "full", "classical_matched"),
    ("VQC on fixed Pi (full - no_vqc)", "full", "no_vqc"),
]


def tsweep_dir(T):
    return os.path.join(RUN["out_dir"], f"tsweep_T{T}")


def t_sweep(Ts=(10, 15, 25, 40), datasets=("FashionMNIST",), variants=TSWEEP_VARIANTS,
            seeds=SEEDS[:5], reuse=True):
    """One folder per T. Runs that already exist at T = 15 (main grid) or T = 25
    (main_T25) are imported instead of re-trained. Everything else matches Config."""
    for T in Ts:
        out = tsweep_dir(T)
        os.makedirs(out, exist_ok=True)
        if reuse and T in EXISTING_T_DIRS:
            n = _import_runs(EXISTING_T_DIRS[T], out, datasets, variants, seeds)
            print(f"T={T}: imported {n} finished runs from {EXISTING_T_DIRS[T]}")
        print(f"\n######## T sweep: T = {T} ########")
        run_grid(make_config(task="multiclass", datasets=datasets, variants=variants,
                             seeds=seeds, T=T, out_dir=out))


def t_sweep_report(Ts=(10, 15, 25, 40), datasets=("FashionMNIST",), show=True):
    """Accuracy vs T per variant and the paired component effects vs T (95 % CI).
    The slope of each effect against T is tested with OLS over all (T, seed) points:
    a positive slope for the Pi benefit means Pi helps more as the encoder improves."""
    from scipy import stats as st
    import matplotlib
    import matplotlib.pyplot as plt
    acc_rows, eff_rows, pts = [], [], []
    for T in Ts:
        df = _load_runs(tsweep_dir(T))
        if df.empty:
            print(f"T={T}: no runs yet")
            continue
        for ds in datasets:
            sub = df[df.dataset == ds]
            if sub.empty:
                continue
            for var, g in sub.groupby("variant"):
                a = g.test_acc.to_numpy() * 100
                half = (st.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / math.sqrt(len(a))
                        if len(a) > 1 else float("nan"))
                acc_rows.append(dict(dataset=ds, T=T, variant=var, n=len(a),
                                     acc_mean=a.mean(), acc_std=a.std(ddof=1) if len(a) > 1
                                     else float("nan"), ci_half=half,
                                     train_time_s=g.train_time_s.mean()))
            piv = sub.pivot(index="seed", columns="variant", values="test_acc")
            for name, a, b in TSWEEP_EFFECTS:
                r = _paired(piv, a, b)
                if r is None:
                    continue
                d = r.pop("d")
                eff_rows.append(dict(dataset=ds, T=T, effect=name, **r))
                pts += [dict(dataset=ds, effect=name, T=T, d=x) for x in d]
    acc = pd.DataFrame(acc_rows)
    eff = pd.DataFrame(eff_rows)
    if acc.empty:
        print("t_sweep_report: nothing to report yet")
        return acc, eff, pd.DataFrame()
    # slope of each paired effect vs T (pp per time step), Holm across effects per dataset
    slope_rows = []
    P = pd.DataFrame(pts)
    for ds in datasets:
        block = []
        for name, _, _ in TSWEEP_EFFECTS:
            q = P[(P.dataset == ds) & (P.effect == name)] if not P.empty else P
            if q.empty or q["T"].nunique() < 2:
                continue
            lr = st.linregress(q["T"], q["d"])
            block.append(dict(dataset=ds, effect=name, n_points=len(q),
                              slope_pp_per_T=lr.slope, slope_se=lr.stderr, p=lr.pvalue))
        for r, pa in zip(block, holm([r["p"] for r in block]) if block else []):
            r["p_holm"] = pa
        slope_rows += block
    slopes = pd.DataFrame(slope_rows)

    out = RUN["out_dir"]
    acc.to_csv(os.path.join(out, "tsweep_accuracy.csv"), index=False)
    eff.to_csv(os.path.join(out, "tsweep_effects.csv"), index=False)
    slopes.to_csv(os.path.join(out, "tsweep_slopes.csv"), index=False)
    print("\nAccuracy vs T (%):")
    print(acc.pivot_table(index=["dataset", "variant"], columns="T", values="acc_mean")
             .round(2).to_string())
    print("\nPaired effects vs T (pp, 95 % CI):")
    for _, r in eff.iterrows():
        print(f"  {r.dataset:12s} T={r['T']:>3}  {r.effect:52s} {r.diff_pp:+6.2f} "
              f"[{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]  d_z={r.d_z:+.2f}  n={r.n}")
    if not slopes.empty:
        print("\nTrend of each effect with T (OLS over seeds, Holm per dataset):")
        print(slopes.round(4).to_string(index=False))

    for ds in datasets:
        a_ds, e_ds = acc[acc.dataset == ds], eff[eff.dataset == ds]
        if a_ds.empty:
            continue
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
        for var, g in a_ds.groupby("variant"):
            g = g.sort_values("T")
            ax1.errorbar(g["T"], g.acc_mean, yerr=g.ci_half, marker="o", capsize=3, label=var)
        ax1.set_xlabel("encoder time steps T")
        ax1.set_ylabel("test accuracy (%)")
        ax1.set_title(f"{ds}: accuracy vs T (mean, 95 % CI)")
        ax1.legend(fontsize=8)
        for name, g in e_ds.groupby("effect"):
            g = g.sort_values("T")
            ax2.plot(g["T"], g.diff_pp, marker="o", label=name)
            ax2.fill_between(g["T"], g.ci_lo, g.ci_hi, alpha=0.15)
        ax2.axhline(0, color="k", lw=0.8)
        ax2.set_xlabel("encoder time steps T")
        ax2.set_ylabel("paired difference (pp)")
        ax2.set_title(f"{ds}: component effects vs T (95 % CI)")
        ax2.legend(fontsize=7)
        fig.tight_layout()
        path = os.path.join(out, f"tsweep_{ds}.png")
        fig.savefig(path, dpi=200)
        print("saved", path)
        if show:
            plt.show()
        plt.close(fig)
    return acc, eff, slopes


# ---------------------------------------------------------------------------
# N11. VQC input rescaling
# ---------------------------------------------------------------------------
class AffineAngle(nn.Module):
    """Per-qubit learnable affine map z' = exp(log_a) * z + b inserted between Pi and the
    head. Initialised to the identity, so every *_affine variant starts exactly at its
    base variant. Weight decay on (log_a, b) pulls back toward the identity, not toward
    a zero scale. With the VQC (theta = pi * z') it learns the angle range; before a
    linear head it adds no capacity (Linear(a*z+b) = Linear'(z)), so it is a control."""

    def __init__(self, n):
        super().__init__()
        self.log_a = nn.Parameter(torch.zeros(n))
        self.b = nn.Parameter(torch.zeros(n))

    def forward(self, z):
        return torch.exp(self.log_a) * z + self.b


class StandardizeAngle(nn.Module):
    """Parameter-free spread: z' = sigmoid(BatchNorm(z)), BN without affine. Maps every
    Pi output to (0, 1), i.e. VQC angles to (0, pi), centred at pi/2 where RY is most
    sensitive. Tests whether the angle RANGE alone explains the VQC deficit."""

    def __init__(self, n):
        super().__init__()
        self.bn = nn.BatchNorm1d(n, affine=False)

    def forward(self, z):
        return torch.sigmoid(self.bn(z))


# variant -> (base variant, rescaler)
RESCALE_VARIANTS = {
    "full_affine": ("full", "affine"),
    "full_bn": ("full", "bn"),
    "learn_full_affine": ("learn_full", "affine"),
    "classical_matched_affine": ("classical_matched", "affine"),
    "no_snp_affine": ("no_snp", "affine"),
}

if not hasattr(Model, "_init_before_rescale"):
    Model._init_before_rescale = Model.__init__


def _init_rescale(self, variant, in_ch, cfg, n_classes=10):
    if variant not in RESCALE_VARIANTS:
        Model._init_before_rescale(self, variant, in_ch, cfg, n_classes)
        return
    base, kind = RESCALE_VARIANTS[variant]
    Model._init_before_rescale(self, base, in_ch, cfg, n_classes)
    # self.variant stays = base, so Model.forward takes the base path unchanged.
    # The rescaler is appended to `mid` (not `head`), so the VQC weights keep the
    # "head.q" prefix that train_one uses for the quantum LR group, and the learnable
    # Pi keeps its "snp." prefix (registered first).
    pre = AffineAngle(cfg.n_qubits) if kind == "affine" else StandardizeAngle(cfg.n_qubits)
    self.mid = nn.Sequential(self.mid, pre)
    self.rescale_kind = kind


Model.__init__ = _init_rescale

RESCALE_DEFAULT = ("full_affine", "full_bn", "learn_full_affine", "classical_matched_affine")
# baselines imported from main_T25 so every comparison is paired on the same seeds
RESCALE_BASELINES = ("full", "learn_full", "no_vqc", "learn_no_vqc", "classical_matched",
                     "no_snp", "snn_readout")

RESCALE_PAIRS = [
    ("full_affine", "full", "learnable angle scaling on VQC input"),
    ("full_bn", "full", "standardised (BN + sigmoid) VQC input"),
    ("learn_full_affine", "learn_full", "learnable angle scaling, learnable Pi"),
    ("classical_matched_affine", "classical_matched", "same affine before classical head (control)"),
    ("full_affine", "classical_matched_affine", "VQC vs matched classical, both rescaled"),
    ("full_affine", "no_vqc", "rescaled VQC vs Pi-only linear readout"),
    ("full_bn", "no_vqc", "standardised VQC vs Pi-only linear readout"),
    ("learn_full_affine", "learn_no_vqc", "rescaled VQC on learnable Pi vs Pi-only"),
    ("no_snp_affine", "no_snp", "learnable angle scaling, rule-free sum"),
    ("full_affine", "no_snp_affine", "Pi rules vs rule-free sum, both rescaled"),
]


def rescale_dir(T=25):
    return os.path.join(RUN["out_dir"], f"rescale_T{T}")


def run_rescaling(datasets=("FashionMNIST", "MNIST"), variants=RESCALE_DEFAULT,
                  seeds=SEEDS[:5], T=25,
                  baselines=("full", "learn_full", "no_vqc", "learn_no_vqc",
                             "classical_matched")):
    """Own folder (keeps the main-table Friedman ranks clean). Baselines at the same T
    are imported from main_T25 (T = 25) or the main grid (T = 15) when available; any
    baseline that is still missing is trained here, so every pair is on the same seeds."""
    out = rescale_dir(T)
    os.makedirs(out, exist_ok=True)
    if T in EXISTING_T_DIRS:
        n = _import_runs(EXISTING_T_DIRS[T], out, datasets, RESCALE_BASELINES, seeds)
        print(f"imported {n} baseline runs from {EXISTING_T_DIRS[T]}")
    run_grid(make_config(task="multiclass", datasets=datasets,
                         variants=tuple(baselines) + tuple(variants), seeds=seeds, T=T,
                         out_dir=out))


def rescale_report(T=25, task="multiclass"):
    """component_tests on RESCALE_PAIRS, written to component_tests_rescale.csv
    (the folder's own component_tests_<task>.csv is left untouched)."""
    out = rescale_dir(T)
    std = os.path.join(out, f"component_tests_{task}.csv")
    backup = open(std, "rb").read() if os.path.exists(std) else None
    try:
        res = component_tests(out_dir=out, task=task, pairs=RESCALE_PAIRS)
    finally:
        if os.path.exists(std):
            shutil.move(std, os.path.join(out, "component_tests_rescale.csv"))
        if backup is not None:
            open(std, "wb").write(backup)
    df = _load_runs(out, task)
    if not df.empty:
        print("\nMean test accuracy (%):")
        print((df.groupby(["dataset", "variant"]).test_acc.agg(["mean", "std", "count"])
                 .assign(mean=lambda x: x["mean"] * 100, std=lambda x: x["std"] * 100)
                 .round(2).to_string()))
    return res


# ---------------------------------------------------------------------------
# N12. VQC input diagnostics: what does the head actually receive?
# ---------------------------------------------------------------------------
def vqc_input_diagnostics(out_dir, datasets=("FashionMNIST",),
                          variants=("full", "full_affine", "full_bn", "learn_full",
                                    "learn_full_affine", "no_snp", "classical_matched"),
                          seeds=SEEDS[:3], T=25, n_batches=20, grad_batches=5):
    """For each trained checkpoint: the head input z (VQC angle = pi * z) per qubit on
    test images, and the head output. Reports
      angle_mean / angle_std     (rad, mean over qubits)
      frac_low / frac_high       share of angles < 0.1 pi / > 0.9 pi  (RY near a pole:
                                 <Z> ~ +-1, gradient d<Z>/dtheta = -sin(theta) ~ 0)
      levels                     distinct head-input values per qubit (discreteness of Pi)
      head_out_std               std of the head output over images (feature spread)
      grad_norm_q                ||dL/dw|| of the quantum weights at the checkpoint
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = make_config(task="multiclass", T=T, out_dir=out_dir)
    rows = []
    for ds in datasets:
        for var in variants:
            for seed in seeds:
                ck = os.path.join(out_dir, "ckpt", f"{run_tag(cfg)}_{ds}_{var}_s{seed}.pt")
                if not os.path.exists(ck):
                    continue
                model, test_loader = load_trained(ds, var, seed, cfg, device)
                if not hasattr(model, "head") or isinstance(model.head, nn.Identity):
                    continue
                cap = {}
                h1 = model.head.register_forward_pre_hook(
                    lambda m, inp: cap.__setitem__("z", inp[0].detach().float().cpu()))
                h2 = model.head.register_forward_hook(
                    lambda m, inp, out: cap.__setitem__("y", out.detach().float().cpu()))
                Z, Y = [], []
                with torch.no_grad():
                    for i, (x, _) in enumerate(test_loader):
                        if i >= n_batches:
                            break
                        model(x.to(device))
                        Z.append(cap["z"])
                        Y.append(cap["y"])
                h1.remove()
                h2.remove()
                Z, Y = torch.cat(Z), torch.cat(Y)
                is_q = any(n.startswith("head.q") for n, _ in model.named_parameters())
                theta = math.pi * Z
                row = dict(dataset=ds, variant=var, seed=seed, quantum_head=is_q,
                           z_mean=Z.mean().item(), z_std=Z.std(0).mean().item(),
                           levels=float(np.mean([torch.unique(Z[:, k]).numel()
                                                 for k in range(Z.shape[1])])),
                           head_out_std=Y.std(0).mean().item())
                if is_q:
                    row.update(angle_mean=theta.mean().item(),
                               angle_std=theta.std(0).mean().item(),
                               frac_low=(theta < 0.1 * math.pi).float().mean().item(),
                               frac_high=(theta > 0.9 * math.pi).float().mean().item())
                    model.train()   # BN uses batch stats here; only the grad norm is read
                    qp = [p for n, p in model.named_parameters() if n.startswith("head.q")]
                    gn = []
                    for i, (x, y) in enumerate(test_loader):
                        if i >= grad_batches:
                            break
                        model.zero_grad(set_to_none=True)
                        loss = torch.nn.functional.cross_entropy(model(x.to(device)),
                                                                 y.to(device))
                        loss.backward()
                        gn.append(torch.sqrt(sum((p.grad ** 2).sum() for p in qp)).item())
                    row["grad_norm_q"] = float(np.mean(gn))
                    model.eval()
                rows.append(row)
                print(ds, var, seed, {k: (round(v, 4) if isinstance(v, float) else v)
                                      for k, v in row.items() if k not in
                                      ("dataset", "variant", "seed")})
    res = pd.DataFrame(rows)
    if res.empty:
        print("vqc_input_diagnostics: no checkpoints found in", out_dir)
        return res
    res.to_csv(os.path.join(out_dir, "vqc_input_diagnostics.csv"), index=False)
    print("\nMean over seeds:")
    print(res.drop(columns="seed").groupby(["dataset", "variant"]).mean(numeric_only=True)
             .round(4).to_string())
    return res


print("N10-N12 add-ons loaded: t_sweep, t_sweep_report, run_rescaling, rescale_report, "
      "vqc_input_diagnostics")



# =============================================================================
# FashionMNIST download helper (notebook cell N1)
# =============================================================================


# --- FashionMNIST: add fallback mirrors + pre-download with retries ---
import time
import torchvision
from torchvision.datasets import FashionMNIST

FashionMNIST.mirrors = [
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
]


def prefetch_fashionmnist(data_root=None):
    data_root = data_root or RUN.get("data_root") or "./data"
    for attempt in range(3):
        try:
            FashionMNIST(root=data_root, train=True,  download=True)
            FashionMNIST(root=data_root, train=False, download=True)
            print("FashionMNIST ready at", data_root)
            break
        except RuntimeError as e:
            print(f"attempt {attempt + 1} failed:\n{e}")
            time.sleep(10)
    else:
        raise RuntimeError("Download failed; place the 4 .gz files manually (see below).")
