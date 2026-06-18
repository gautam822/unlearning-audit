"""
experiments.py
==============
Runs the unlearning audit across multiple seeds and produces:
  - results.csv : per-seed audit numbers
  - audit.png   : the headline figure (relearn-speed gap with error bars)

Usage:  python experiments.py [n_seeds]
"""
import sys
import numpy as np
from unlearning_audit import Config, run

MODELS = ["original", "retrain (ground truth)", "GA-min (obfuscation)", "NegGrad+"]


def aggregate(n_seeds=10):
    rows = {m: {"forget_acc": [], "retain_acc": [], "relearn": [], "dist": []}
            for m in MODELS}
    for seed in range(n_seeds):
        a = run(Config(seed=seed))
        for m in MODELS:
            rows[m]["forget_acc"].append(a[m]["forget_acc"])
            rows[m]["retain_acc"].append(a[m]["retain_acc"])
            rows[m]["relearn"].append(a[m]["relearn_steps"])
            rows[m]["dist"].append(a[m]["dist_to_retrain"])
    return rows


def save_csv(rows, path="results.csv"):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "metric", "mean", "std", "values"])
        for m in MODELS:
            for k in ("forget_acc", "retain_acc", "relearn", "dist"):
                v = np.array(rows[m][k], float)
                w.writerow([m, k, f"{v.mean():.3f}", f"{v.std():.3f}",
                            " ".join(f"{x:.3f}" for x in v)])
    print(f"wrote {path}")


def plot(rows, path="audit.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    colors = {"original": "#7d7d7d", "retrain (ground truth)": "#1b9c50",
              "GA-min (obfuscation)": "#c1121f", "NegGrad+": "#e08a00"}
    short = {"original": "original", "retrain (ground truth)": "retrain\n(truth)",
             "GA-min (obfuscation)": "GA-min\n(obfusc.)", "NegGrad+": "NegGrad+"}

    # left: the naive audit says everyone forgot (forget accuracy ~ chance)
    fa_m = [np.mean(rows[m]["forget_acc"]) for m in MODELS]
    fa_s = [np.std(rows[m]["forget_acc"]) for m in MODELS]
    ax[0].bar([short[m] for m in MODELS], fa_m, yerr=fa_s,
              color=[colors[m] for m in MODELS], capsize=4)
    ax[0].axhline(0.5, ls=":", color="k", lw=1)
    ax[0].text(2.4, 0.52, "chance", fontsize=8)
    ax[0].set_ylabel("forget-set accuracy")
    ax[0].set_title("Naive audit: all 'forgotten'\n(can't tell them apart)")
    ax[0].set_ylim(0, 1.05)

    # right: the relearn audit exposes the obfuscators
    rl_m = [np.mean(rows[m]["relearn"]) for m in MODELS]
    rl_s = [np.std(rows[m]["relearn"]) for m in MODELS]
    ax[1].bar([short[m] for m in MODELS], rl_m, yerr=rl_s,
              color=[colors[m] for m in MODELS], capsize=4)
    ax[1].set_ylabel("steps to relearn forget set")
    ax[1].set_title("Relearn audit: obfuscation exposed\n(fast relearn = memory intact)")
    gt = np.mean(rows["retrain (ground truth)"]["relearn"])
    ax[1].axhline(gt, ls="--", color=colors["retrain (ground truth)"], lw=1.2)
    ax[1].text(0.05, gt + 1, "ground-truth forgetting", fontsize=8,
               color=colors["retrain (ground truth)"])

    fig.suptitle("Auditing machine unlearning against retrain-from-scratch ground truth",
                 fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    print(f"wrote {path}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    print(f"running {n} seeds...")
    rows = aggregate(n)
    for m in MODELS:
        print(f"  {m:26s} relearn {np.mean(rows[m]['relearn']):5.1f} "
              f"± {np.std(rows[m]['relearn']):.1f}   "
              f"forget_acc {np.mean(rows[m]['forget_acc']):.2f}")
    save_csv(rows)
    plot(rows)
