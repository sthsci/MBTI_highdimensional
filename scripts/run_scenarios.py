"""Simulate the explorer's scenarios and write docs/data/*.json.

Each scenario: 2000 synthetic people answer the 48-item questionnaire. We
score them (sum score and Bayesian posterior), run PCA / UMAP / t-SNE, cluster
them five ways and compare everything with the true type.

    python scripts/run_scenarios.py            # all scenarios
    python scripts/run_scenarios.py --quick    # 600 people, for a smoke test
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

from mbti_sim import NAMES, SIGNS, make_item_bank, simulate  # noqa: E402
from mbti_sim import analysis as A  # noqa: E402
from mbti_sim.bayes import calibration, posterior  # noqa: E402
from mbti_sim.scoring import sum_score_type  # noqa: E402

OUT = ROOT / "docs" / "data"

BIMODALITY = [0.0, 0.5, 0.75, 0.9]
PRIORS = ["uniform", "us"]


def r(x, nd=3):
    """Round arrays for compact JSON."""
    return np.round(np.asarray(x, dtype=float), nd).tolist()


def run_one(bank, w: float, prior: str, n: int, seed: int) -> dict:
    t0 = time.time()
    pop = simulate(n, bank, w, prior, seed=seed)
    truth = pop.types

    # Scoring that knows the questionnaire
    st = sum_score_type(pop.X, bank)
    st2 = sum_score_type(pop.X_retest, bank)
    post = posterior(pop.X, bank, w, prior)
    post2 = posterior(pop.X_retest, bank, w, prior)

    # Unsupervised analysis that does not
    Z = A.standardise(pop.X)
    scores, evr, load = A.pca(Z, 10, seed)
    pc4, pc10 = scores[:, :4], scores[:, :10]
    emb_u = A.umap_embed(pc10, seed)
    emb_t = A.tsne_embed(pc10, seed)
    clusters = A.cluster_all(pc4, pc10, emb_u, 16, seed)
    bic = A.bic_curve(pc4, 24, 2, seed)

    rot = A.varimax(load[:, :4])
    # order and sign rotated factors to match scales EI, SN, TF, JP
    signed = rot * bank.key[:, None]
    order, signs = [], []
    for d in range(4):
        mass = np.array([np.abs(signed[bank.scale == d, f]).mean() if f not in order else -1
                         for f in range(4)])
        f = int(mass.argmax())
        order.append(f)
        signs.append(np.sign(signed[bank.scale == d, f].mean()) or 1.0)
    rot = rot[:, order] * np.array(signs)[None, :]

    methods = {
        "sum_score": st, "bayes": post.map_type,
        **clusters,
    }
    metrics = {k: A.agreement(truth, v) for k, v in methods.items()}
    for k in ("sum_score", "bayes"):
        metrics[k]["accuracy"] = float(np.mean(methods[k] == truth))
    metrics["sum_score"]["retest_same"] = float(np.mean(st == st2))
    metrics["bayes"]["retest_same"] = float(np.mean(post.map_type == post2.map_type))
    metrics["bayes"]["mean_map_prob"] = float(post.map_prob.mean())
    metrics["letter_accuracy_sum"] = r(np.mean((pop.theta > 0) == (SIGNS[st] > 0), axis=0))

    sil = {
        "pca4": A.silhouette(pc4, truth, seed),
        "pca2": A.silhouette(scores[:, :2], truth, seed),
        "umap": A.silhouette(emb_u, truth, seed),
        "tsne": A.silhouette(emb_t, truth, seed),
    }

    def norm2(E):
        E = E - E.mean(0)
        return E / np.abs(E).max()

    out = {
        "id": f"w{int(round(w * 100)):02d}_{prior}",
        "bimodality": w, "prior": prior, "n": n, "seed": seed,
        "items_per_scale": int(bank.n_items // 4),
        "people": {
            "type": truth.tolist(),
            "theta": [r(pop.theta[:, d], 2) for d in range(4)],
            "sum_type": st.tolist(),
            "retest_type": st2.tolist(),
            "bayes_type": post.map_type.tolist(),
            "bayes_p": r(post.map_prob, 3),
            "letter_p": [r(post.letter_prob[:, d], 3) for d in range(4)],
            "emb": {
                "pca": [r(norm2(scores[:, :2])[:, i], 3) for i in range(2)],
                "umap": [r(norm2(emb_u)[:, i], 3) for i in range(2)],
                "tsne": [r(norm2(emb_t)[:, i], 3) for i in range(2)],
            },
            "clusters": {k: v.tolist() for k, v in clusters.items()},
        },
        "metrics": metrics,
        "silhouette": {k: round(v, 4) for k, v in sil.items()},
        "scree": r(evr[:15], 4),
        "loadings": [r(row, 3) for row in rot],
        "bic": r(bic, 1),
        "bic_best_k": int(np.argmin(bic) + 1),
        "calibration": calibration(post.map_prob, post.map_type == truth),
        "seconds": round(time.time() - t0, 1),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    n = 600 if args.quick else args.n

    OUT.mkdir(parents=True, exist_ok=True)
    bank = make_item_bank(12, seed=7)
    (OUT / "items.json").write_text(json.dumps(
        {"items": bank.to_json(), "scales": ["EI", "SN", "TF", "JP"], "names": NAMES}))

    index = []
    for prior in PRIORS:
        for w in BIMODALITY:
            res = run_one(bank, w, prior, n, args.seed)
            (OUT / f"scenario_{res['id']}.json").write_text(json.dumps(res, separators=(",", ":")))
            m = res["metrics"]
            print(f"{res['id']:>14}  sum {m['sum_score']['accuracy']:.3f}  bayes {m['bayes']['accuracy']:.3f}"
                  f"  retest {m['sum_score']['retest_same']:.3f}  kmeans ARI {m['kmeans_pca']['ari']:.3f}"
                  f"  gmm {m['gmm_pca']['ari']:.3f}  louvain {m['louvain_knn']['ari']:.3f}"
                  f" ({m['louvain_knn']['n_clusters']} cl)  kmeans-umap {m['kmeans_umap']['ari']:.3f}"
                  f"  BIC k={res['bic_best_k']}  {res['seconds']}s", flush=True)
            index.append({"id": res["id"], "bimodality": w, "prior": prior,
                          "metrics": m, "silhouette": res["silhouette"],
                          "bic_best_k": res["bic_best_k"]})
    (OUT / "index.json").write_text(json.dumps(index, separators=(",", ":")))


if __name__ == "__main__":
    main()
