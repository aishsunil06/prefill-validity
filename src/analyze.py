"""Analyse the four conditions.

Headline question: a probe trained on M's OWN continuations - how much does it
lose when applied to PREFILLED continuations from another model?

self_b is the control transfer (same model, different sample). The gap between
the self_b transfer and the `other` transfer is the cost of prefilling.
"""
import json, sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import linear_cka, mean_cosine

OUT = Path(__file__).resolve().parent.parent / "out"
rng = np.random.default_rng(0)


def probe():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000))


def boot_auc(y, s, n=2000):
    vals = []
    idx = np.arange(len(y))
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[b])) < 2:
            continue
        vals.append(roc_auc_score(y[b], s[b]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    src = OUT / (sys.argv[1] if len(sys.argv) > 1 else "activations.npz")
    d = np.load(src)
    print(f"source: {src.name}")
    y = d["labels"]
    A = {c: d[f"act_{c}"] for c in ["self_a", "self_b", "other", "shuffled"]}
    n, L, H = A["self_a"].shape
    print(f"n={n} layers={L} hidden={H}  class balance={y.mean():.2f}\n")

    # ---- 1. NLL of each condition's continuation under M ----
    print("== mean NLL per continuation token under M ==")
    for c in A:
        v = d[f"nll_{c}"]
        se = v.std(ddof=1) / np.sqrt(len(v))
        print(f"  {c:9s} {v.mean():.3f}  +/- {1.96*se:.3f}")

    # ---- 2. per-layer representational similarity vs self_a ----
    print("\n== similarity to self_a by layer (cosine / CKA) ==")
    sims = {c: {"cos": [], "cka": []} for c in ["self_b", "other", "shuffled"]}
    rand_cka = []
    for l in range(L):
        ref = A["self_a"][:, l, :]
        perm = ref[rng.permutation(n)]
        rand_cka.append(linear_cka(ref, perm))
        for c in sims:
            sims[c]["cos"].append(mean_cosine(ref, A[c][:, l, :]))
            sims[c]["cka"].append(linear_cka(ref, A[c][:, l, :]))
    print("  layer |  self_b cos/cka |   other cos/cka | shuffled cos/cka | rand cka")
    for l in list(range(0, L, 4)) + [L - 1]:
        print(f"  {l:5d} |  {sims['self_b']['cos'][l]:.3f}/{sims['self_b']['cka'][l]:.3f}    |"
              f"  {sims['other']['cos'][l]:.3f}/{sims['other']['cka'][l]:.3f}    |"
              f"  {sims['shuffled']['cos'][l]:.3f}/{sims['shuffled']['cka'][l]:.3f}     |"
              f"  {rand_cka[l]:.3f}")

    # ---- 3. probe transfer (the headline) ----
    print("\n== probe transfer: train on self_a, test elsewhere ==")
    res = {}
    for l in range(L):
        Xa = A["self_a"][:, l, :]
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        oof = np.zeros(n)
        for tr, te in cv.split(Xa, y):
            p = probe().fit(Xa[tr], y[tr])
            oof[te] = p.predict_proba(Xa[te])[:, 1]
        in_auc = roc_auc_score(y, oof)

        full = probe().fit(Xa, y)
        t = {c: roc_auc_score(y, full.predict_proba(A[c][:, l, :])[:, 1])
             for c in ["self_b", "other", "shuffled"]}
        res[l] = {"in": in_auc, **t}

    best = max(res, key=lambda l: res[l]["in"])
    print("  layer | in-cond(CV) | ->self_b | ->other | ->shuffled")
    for l in list(range(0, L, 4)) + [L - 1]:
        r = res[l]
        print(f"  {l:5d} |    {r['in']:.3f}    |  {r['self_b']:.3f}   |  {r['other']:.3f}  |   {r['shuffled']:.3f}")

    r = res[best]
    Xa = A["self_a"][:, best, :]
    full = probe().fit(Xa, y)
    lo_b, hi_b = boot_auc(y, full.predict_proba(A["self_b"][:, best, :])[:, 1])
    lo_o, hi_o = boot_auc(y, full.predict_proba(A["other"][:, best, :])[:, 1])

    print(f"\n  BEST LAYER {best} (by in-condition CV AUC)")
    print(f"    in-condition CV AUC    {r['in']:.3f}")
    print(f"    -> self_b  (control)   {r['self_b']:.3f}  95% CI [{lo_b:.3f}, {hi_b:.3f}]")
    print(f"    -> other   (prefilled) {r['other']:.3f}  95% CI [{lo_o:.3f}, {hi_o:.3f}]")
    print(f"    PREFILL COST           {r['self_b'] - r['other']:+.3f} AUC")

    json.dump({"n": int(n), "layers": int(L), "best_layer": int(best),
               "auc": {k: float(v) for k, v in r.items()},
               "ci_self_b": [lo_b, hi_b], "ci_other": [lo_o, hi_o],
               "prefill_cost_auc": float(r["self_b"] - r["other"]),
               "nll": {c: float(d[f"nll_{c}"].mean()) for c in A},
               "per_layer_auc": {str(k): {kk: float(vv) for kk, vv in v.items()} for k, v in res.items()},
               "sims": {c: {m: [float(x) for x in vals] for m, vals in s.items()} for c, s in sims.items()},
               "rand_cka": [float(x) for x in rand_cka]},
              open(OUT / "results.json", "w"), indent=1)
    print(f"\n  wrote {OUT/'results.json'}")


if __name__ == "__main__":
    main()
