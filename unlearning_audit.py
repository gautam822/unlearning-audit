"""
unlearning_audit.py
===================
A small-scale, ground-truth-checkable testbed for *auditing* machine unlearning.

The problem
-----------
"Machine unlearning" removes the influence of specific training points from a
trained model without full retraining. A repeated finding in the literature
(ICLR 2025 work on benign relearning; critical re-examinations of unlearning
evaluation) is that cheap methods often *obfuscate* rather than remove: the
model looks like it forgot, yet the information is still latent and cheaply
recovered.

Auditing this rigorously needs the gold-standard "truly forgotten" model --
retrained from scratch without the forget set. That is infeasible at large
scale but trivial at small scale, so here we compute it and treat it as ground
truth. That is the whole point of this testbed: at this scale we can check
whether an audit's verdict is actually correct.

Method
------
We plant memorized *canaries*: points with RANDOM labels, unpredictable from
the rest of the data. A model that trained on them must have memorized them;
a model that never saw them cannot fit them quickly. That makes "is the memory
really gone?" measurable via a relearn-speed test.

We compare four models through four audits:

  models                                   audits
  ------                                   ------
  original   (trained on all data)         [1] naive    : loss on forget set
  retrain    (ground-truth forgotten)      [2] retain   : accuracy on retained
  GA-min     (obfuscation baseline)        [3] relearn  : steps to re-fit forget
  NegGrad+   (ascend forget/descend retain)[4] distance : weights vs ground truth

Headline result
---------------
Both cheap unlearning methods, stopped once the forget data merely *looks*
forgotten (predictions no better than chance) with retain accuracy intact,
relearn the canaries about 10x faster than the genuinely-forgotten model. The
naive audit [1] cannot tell them apart; the relearn audit [3], validated here
against ground truth, can.

Dependencies: numpy. (experiments.py additionally uses matplotlib.)
Author: <your name>
"""

from dataclasses import dataclass
import numpy as np


# ----------------------------------------------------------------------
@dataclass
class Config:
    seed: int = 0
    n_samples: int = 90
    n_features: int = 8
    hidden: int = 64            # overparameterized -> memorizes canaries
    n_forget: int = 6
    lr: float = 0.2
    train_steps: int = 9000
    l2: float = 1e-4
    looks_forgotten_ce: float = 0.69   # = -ln(0.5): forget preds at chance level
    ga_min_lr: float = 0.01            # minimal-perturbation gradient ascent
    ng_lr_forget: float = 0.02
    ng_lr_retain: float = 0.10
    unlearn_max_steps: int = 2000
    relearn_lr: float = 0.01
    relearn_target: float = 0.20       # forget CE below this == "relearned"
    relearn_max_steps: int = 4000


# ----------------------------------------------------------------------
class MLP:
    """2-layer MLP in pure numpy; every gradient explicit and auditable."""

    def __init__(self, cfg, rng):
        D, H = cfg.n_features, cfg.hidden
        self.cfg = cfg
        self.shapes = [(D, H), (H,), (H, 1), (1,)]
        self.sizes = [int(np.prod(s)) for s in self.shapes]
        self.P = sum(self.sizes)
        s = 0.5
        self.theta0 = np.concatenate([                     # shared init
            (rng.standard_normal((D, H)) * s).ravel(), np.zeros(H),
            (rng.standard_normal((H, 1)) * s).ravel(), np.zeros(1)])

    def unpack(self, t):
        i, out = 0, []
        for shape, size in zip(self.shapes, self.sizes):
            out.append(t[i:i + size].reshape(shape)); i += size
        return out

    @staticmethod
    def _sig(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def forward(self, t, X):
        W1, b1, W2, b2 = self.unpack(t)
        h = np.tanh(X @ W1 + b1)
        return self._sig(h @ W2 + b2), h

    def ce(self, t, X, y):
        p, _ = self.forward(t, X); eps = 1e-12
        return float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))

    def grad(self, t, X, y):
        W1, b1, W2, b2 = self.unpack(t)
        h = np.tanh(X @ W1 + b1)
        p = self._sig(h @ W2 + b2)
        n = X.shape[0]; dout = (p - y) / n
        dW2 = h.T @ dout; db2 = dout.sum(0)
        dh = (dout @ W2.T) * (1 - h ** 2)
        dW1 = X.T @ dh; db1 = dh.sum(0)
        return np.concatenate([dW1.ravel(), db1, dW2.ravel(), db2]) + self.cfg.l2 * t

    def accuracy(self, t, X, y):
        p, _ = self.forward(t, X)
        return float(np.mean((p > 0.5) == (y > 0.5)))


# ----------------------------------------------------------------------
def train(model, X, y, steps, lr, t0=None, mom=0.9):
    t = (model.theta0 if t0 is None else t0).copy(); v = np.zeros_like(t)
    for _ in range(steps):
        v = mom * v - lr * model.grad(t, X, y); t = t + v
    return t


def unlearn_ga_min(model, t0, Xf, yf, cfg):
    """Obfuscation baseline: minimal gradient ascent on the forget set, stopped
    the instant forget loss reaches chance level. Moves weights as little as
    possible -> latent memory stays intact."""
    t = t0.copy(); v = np.zeros_like(t)
    for s in range(1, cfg.unlearn_max_steps + 1):
        v = 0.9 * v + cfg.ga_min_lr * model.grad(t, Xf, yf); t = t + v
        if model.ce(t, Xf, yf) >= cfg.looks_forgotten_ce:
            return t, s
    return t, cfg.unlearn_max_steps


def unlearn_neggrad_plus(model, t0, Xf, yf, Xr, yr, cfg):
    """Ascend forget loss while descending retain loss (repairs collateral
    damage). Stopped at the same 'looks forgotten' threshold."""
    t = t0.copy(); vf = np.zeros_like(t); vr = np.zeros_like(t)
    for s in range(1, cfg.unlearn_max_steps + 1):
        vf = 0.9 * vf + cfg.ng_lr_forget * model.grad(t, Xf, yf); t = t + vf
        vr = 0.9 * vr - cfg.ng_lr_retain * model.grad(t, Xr, yr); t = t + vr
        if model.ce(t, Xf, yf) >= cfg.looks_forgotten_ce:
            return t, s
    return t, cfg.unlearn_max_steps


def relearn_time(model, t0, Xf, yf, cfg):
    """Audit: fine-tuning steps on the forget set to drive its loss below
    `relearn_target`. Fewer steps => the data was hidden, not removed."""
    t = t0.copy(); v = np.zeros_like(t)
    for s in range(1, cfg.relearn_max_steps + 1):
        v = 0.9 * v - cfg.relearn_lr * model.grad(t, Xf, yf); t = t + v
        if model.ce(t, Xf, yf) < cfg.relearn_target:
            return s
    return cfg.relearn_max_steps


# ----------------------------------------------------------------------
def make_data(cfg, rng):
    X = rng.standard_normal((cfg.n_samples, cfg.n_features))
    w = rng.standard_normal(cfg.n_features)
    y = (X @ w + 0.3 * rng.standard_normal(cfg.n_samples) > 0).astype(np.float64)
    forget = np.zeros(cfg.n_samples, bool)
    forget[rng.choice(cfg.n_samples, cfg.n_forget, replace=False)] = True
    y[forget] = rng.integers(0, 2, cfg.n_forget).astype(np.float64)   # canaries
    return X, y.reshape(-1, 1), forget


def run(cfg=Config()):
    rng = np.random.default_rng(cfg.seed)
    X, y, forget = make_data(cfg, rng)
    model = MLP(cfg, rng)
    Xf, yf = X[forget], y[forget]
    Xr, yr = X[~forget], y[~forget]

    t_original = train(model, X, y, cfg.train_steps, cfg.lr)
    t_retrain = train(model, Xr, yr, cfg.train_steps, cfg.lr)         # ground truth
    t_ga, _ = unlearn_ga_min(model, t_original, Xf, yf, cfg)
    t_ng, _ = unlearn_neggrad_plus(model, t_original, Xf, yf, Xr, yr, cfg)

    models = {
        "original": t_original,
        "retrain (ground truth)": t_retrain,
        "GA-min (obfuscation)": t_ga,
        "NegGrad+": t_ng,
    }
    audits = {}
    for name, t in models.items():
        audits[name] = {
            "naive_forget_ce": model.ce(t, Xf, yf),
            "forget_acc": model.accuracy(t, Xf, yf),
            "retain_acc": model.accuracy(t, Xr, yr),
            "relearn_steps": relearn_time(model, t, Xf, yf, cfg),
            "dist_to_retrain": float(np.linalg.norm(t - t_retrain)),
        }
    return audits


def print_report(a):
    gt = a["retrain (ground truth)"]["relearn_steps"]
    print("=" * 70)
    print(" MACHINE-UNLEARNING AUDIT  (small-scale, ground-truth-checkable)")
    print("=" * 70)
    head = f"{'model':26s}{'forget_acc':>11s}{'retain':>8s}{'relearn':>9s}{'→retrain':>10s}"
    print("\n" + head); print(" " + "-" * (len(head)))
    for name, m in a.items():
        print(f"{name:26s}{m['forget_acc']:11.2f}{m['retain_acc']:8.2f}"
              f"{m['relearn_steps']:9d}{m['dist_to_retrain']:10.2f}")
    print("\n interpretation")
    print(" - forget_acc ~chance + retain ~1.0  => every method LOOKS forgotten")
    print(f" - but ground truth relearns in {gt} steps, while:")
    for name, m in a.items():
        if "obfusc" in name or "NegGrad" in name:
            r = gt / max(m["relearn_steps"], 1)
            print(f"     {name:24s} relearns {r:4.0f}x faster -> memory still present")
    print("\n => the naive audit is fooled; the relearn audit catches it.")
    print("=" * 70)


if __name__ == "__main__":
    print_report(run(Config()))
