# Auditing Machine Unlearning Against Ground Truth

A small-scale testbed that asks a simple question: **when a model claims to have
"unlearned" some data, is the data actually gone — or just hidden?**

At small scale you can compute the one thing large-scale unlearning research
usually can't afford: the gold-standard *retrained-from-scratch* model that
genuinely never saw the forgotten data. This repo uses that ground truth to
check whether common unlearning methods truly remove information, and whether
standard audits can tell the difference. It reproduces, in a controlled setting,
a failure mode reported in the recent literature: cheap unlearning often
**obfuscates rather than removes**.

## The idea

We plant **canaries** — a handful of training points with *random* labels,
unpredictable from the rest of the data. Anything that fits them must have
*memorized* them, which makes "is the memory still there?" measurable.

We then compare four models through four audits:

| model | what it is |
|---|---|
| `original` | trained on all data (memorizes the canaries) |
| `retrain` | trained from scratch **without** the canaries — **ground truth** |
| `GA-min` | `original` after minimal gradient-ascent unlearning (obfuscation baseline) |
| `NegGrad+` | `original` after ascending forget-loss while descending retain-loss |

Audits: **(1)** forget-set accuracy (the naive check), **(2)** retain accuracy
(did we damage the model?), **(3)** *relearn time* — how many fine-tuning steps
to re-fit the canaries (fast relearn ⇒ memory was hidden, not removed), and
**(4)** weight-space distance to the ground-truth model.

## Key result

Both unlearning methods are stopped once the canaries merely *look* forgotten
(forget accuracy near chance) while retain accuracy stays at ~1.0 — so they pass
the naive audit. The relearn audit, validated here against ground truth, tells a
different story.

Across 10 seeds:

| model | forget acc | retain acc | relearn steps |
|---|---|---|---|
| original | 1.00 | 1.00 | 1.0 |
| retrain (ground truth) | 0.55 | 1.00 | **16.6 ± 13.5** |
| GA-min (obfuscation) | 0.73 | 1.00 | **5.0 ± 0.8** |
| NegGrad+ | 0.75 | 1.00 | **4.6 ± 1.4** |

The genuinely-forgotten model relearns its canaries **~2–3x slower** than the
"unlearned" models (median 2.2x, mean 3.1x), and the gap points the right way in
**9 of 10 seeds**. A practitioner without ground truth — i.e. anyone at real
scale — would read the naive audit as success and never see the residual memory.

![audit figure](audit.png)

## What this is, and isn't

This is a **reproduction-and-characterization** study, not a new method or a
novel result. The "obfuscation, not removal" phenomenon and the relearn-time
audit both exist in the literature (see references). The contribution here is a
clean, fully ground-truth-checkable demonstration at a scale where the
counterfactual model is actually computable — useful for building intuition and
for testing audit ideas before scaling them.

**Honest limitations.** Tiny model (2-layer MLP, ~600 params), synthetic data,
full-batch optimization, one unlearning family. In 1 of 10 seeds the planted
canaries happened to be predictable from the retained data, so there was no real
memory to detect and the audit correctly showed no gap — a reminder that
relearn-time audits only work when the forget set is genuinely
memorization-dependent. None of this is validated at realistic scale.

## Run it

```bash
pip install -r requirements.txt
python unlearning_audit.py      # single-seed report
python experiments.py 10        # 10 seeds -> results.csv + audit.png
```

Everything is pure NumPy (plus Matplotlib for the figure); the MLP, its
gradients, the Hessian-free unlearning updates, and all audits are implemented
from scratch so each step is inspectable.

## References

- Bourtoule et al., *Machine Unlearning* (SISA), IEEE S&P 2021.
- Koh & Liang, *Understanding Black-box Predictions via Influence Functions*, ICML 2017.
- Hu et al., *Jogging the Memory of Unlearned LLMs via Benign Relearning*, ICLR 2025.
- Kim et al., *Are We Truly Forgetting? A Critical Re-examination of Machine Unlearning Evaluation Protocols*, arXiv:2503.06991.
- *Towards Reliable Forgetting: A Survey on Machine Unlearning Verification*, arXiv:2506.15115.
