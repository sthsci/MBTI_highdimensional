"""Parameter sweeps -> docs/data/sweep.json.

A. How separated must the types be before clustering finds them?
   bimodality w from 0 (continuum) to 0.95 (16 tight islands), 12 items per scale.
B. How much does test length matter?
   items per scale from 2 to 36, at w = 0, 0.75 and 0.9.

    python scripts/run_sweep.py [--seeds 3] [--n 1500]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mbti_sim import make_item_bank, simulate  # noqa: E402
from mbti_sim import analysis as A  # noqa: E402
from mbti_sim.bayes import posterior  # noqa: E402
from mbti_sim.scoring import sum_score_type  # noqa: E402

OUT = ROOT / "docs" / "data" / "sweep.json"
W_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
K_GRID = [2, 4, 6, 8, 12, 18, 24, 36]
K_W = [0.0, 0.75, 0.9]


def evaluate(bank, w, n, seed, full=True) -> dict:
    pop = simulate(n, bank, w, "uniform", seed=seed)
    truth = pop.types
    st = sum_score_type(pop.X, bank)
    st2 = sum_score_type(pop.X_retest, bank)
    post = posterior(pop.X, bank, w, "uniform")
    scores, _, _ = A.pca(A.standardise(pop.X), 10, seed)
    pc4, pc10 = scores[:, :4], scores[:, :10]
    emb_u = A.umap_embed(pc10, seed) if full else None
    cl = A.cluster_all(pc4, pc10, emb_u, 16, seed)
    bic = A.bic_curve(pc4, 20, 1, seed)
    out = {
        "sum_acc": float(np.mean(st == truth)),
        "bayes_acc": float(np.mean(post.map_type == truth)),
        "retest_same": float(np.mean(st == st2)),
        "bayes_conf": float(post.map_prob.mean()),
        "bic_k": int(np.argmin(bic) + 1),
        "sil_pca4": A.silhouette(pc4, truth, seed),
    }
    for k, v in cl.items():
        out["ari_" + k] = A.agreement(truth, v)["ari"]
    out["louvain_k"] = int(len(np.unique(cl["louvain_knn"])))
    return out


def summarise(runs: list[dict]) -> dict:
    keys = runs[0].keys()
    return {k: {"mean": round(float(np.mean([r[k] for r in runs])), 4),
                "sd": round(float(np.std([r[k] for r in runs])), 4)} for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n", type=int, default=1500)
    args = ap.parse_args()
    seeds = range(100, 100 + args.seeds)

    t0 = time.time()
    bank12 = make_item_bank(12, seed=7)
    sweep_w = []
    for w in W_GRID:
        s = summarise([evaluate(bank12, w, args.n, sd) for sd in seeds])
        sweep_w.append({"w": w, **s})
        print(f"w={w:.2f}  kmeans {s['ari_kmeans_pca']['mean']:.3f}  louvain {s['ari_louvain_knn']['mean']:.3f}"
              f"  bayes {s['bayes_acc']['mean']:.3f}  BIC k {s['bic_k']['mean']:.1f}  [{time.time() - t0:.0f}s]",
              flush=True)

    sweep_k = []
    for w in K_W:
        for K in K_GRID:
            bank = make_item_bank(K, seed=7)
            s = summarise([evaluate(bank, w, args.n, sd, full=False) for sd in seeds])
            sweep_k.append({"w": w, "items_per_scale": K, **s})
            print(f"w={w:.2f} K={K:2d}  sum {s['sum_acc']['mean']:.3f}  bayes {s['bayes_acc']['mean']:.3f}"
                  f"  kmeans {s['ari_kmeans_pca']['mean']:.3f}  [{time.time() - t0:.0f}s]", flush=True)

    OUT.write_text(json.dumps({"n": args.n, "seeds": args.seeds,
                               "by_bimodality": sweep_w, "by_items": sweep_k}, separators=(",", ":")))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
