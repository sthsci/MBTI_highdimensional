# MBTI as single-cell data

Can MBTI typing be framed as a Bayesian problem, and do the 16 types show up as
clusters if you treat questionnaire answers like a gene-expression matrix?

This repo simulates people with **known** MBTI types answering a 48-item
questionnaire, then:

1. scores them the classical way (keyed sum per scale, take the sign) and the
   Bayesian way (posterior over the 16 types under an IRT likelihood), and
2. analyses the raw answer matrix the way single-cell RNA data are analysed
   (items = genes, people = cells, types = cell types): PCA, UMAP, t-SNE,
   k-means / GMM / Ward / Louvain clustering, and a BIC model comparison,
   each compared with the ground-truth type.

The interactive results page is [`docs/index.html`](docs/index.html) (serve
`docs/` with any static server, or turn on GitHub Pages for `docs/`).

## The model

```
type          ~ Categorical(pi)                     # equal, or approx. US frequencies
|theta_d|     ~ Normal(sqrt(w), 1 - w) truncated to the type's side, d = EI, SN, TF, JP
x_j | theta   ~ graded response model on theta_{scale(j)}   # 7-point Likert
P(x_j >= c | theta) = sigmoid(a_j * (k_j * theta - tau_jc))
```

* `w` (type separation) is the one knob that matters. `w = 0` gives each trait
  a single bell curve (closest to real MBTI score distributions, which are
  unimodal): the "type" is only which side of zero you fall on. As `w -> 1`
  each trait splits into two lumps and the 16 types become separate islands.
  The true type is always `sign(theta)`.
* 12 items per scale, half reverse-keyed, discrimination 0.9–2.0. Each scale's
  sum score has reliability ≈ 0.87, close to published values for the MBTI.
* A retest draws fresh answers from the same `theta`.

### The Bayesian framing

```
P(type | x) ∝ pi_type * prod_d ∫ p(theta_d | type_d) * prod_{j in d} P(x_j | theta_d) dtheta_d
```

Because every item loads on one scale, the 4-D problem splits into four 1-D
integrals (done on a grid in `mbti_sim/bayes.py`) joined through the type
prior. You get a calibrated probability for each of the 16 types and for each
letter, adaptive question choice by expected information gain (in the page),
and "are there 16 types?" becomes a model comparison (the BIC curves).

## Results (2,000 people per scenario, 48 items)

| w | type prior | sum-score correct | Bayes correct | same type on retest | k-means ARI | GMM ARI | Louvain ARI (clusters) | k-means on UMAP ARI | BIC-preferred k |
|---|---|---|---|---|---|---|---|---|---|
| 0 (continuum) | uniform | 59% | 61% | 48% | 0.26 | 0.19 | 0.19 (11) | 0.19 | 1 |
| 0.5 | uniform | 71% | 72% | 61% | 0.45 | 0.38 | 0.32 (11) | 0.33 | 3 |
| 0.75 | uniform | 79% | 80% | 69% | 0.61 | 0.57 | 0.41 (10) | 0.48 | 7 |
| 0.9 | uniform | 90% | 91% | 83% | 0.80 | 0.73 | 0.70 (14) | 0.75 | 9 |
| 0 (continuum) | us | 60% | 66% | 49% | 0.26 | 0.23 | 0.24 (9) | 0.21 | 3 |
| 0.5 | us | 72% | 75% | 62% | 0.41 | 0.39 | 0.33 (10) | 0.31 | 5 |
| 0.75 | us | 80% | 81% | 70% | 0.53 | 0.54 | 0.51 (10) | 0.45 | 7 |
| 0.9 | us | 91% | 92% | 84% | 0.78 | 0.79 | 0.77 (11) | 0.65 | 11 |

What it shows:

* **Clustering always returns clusters.** On the continuum, Louvain still finds
  11 communities and k-means returns the 16 you ask for, but they match the true
  types at ARI ≈ 0.2–0.26. Only the model comparison (BIC) says "one population".
* **PCA finds the four scales, not the types.** In every scenario PC1–4 carry
  ~11% of the variance each and PC5 drops to ~2%; after varimax each component
  is one scale. Whether types exist depends on how scores are distributed along
  those axes, which PCA does not see.
* **Even real types are blurred by measurement noise.** At `w = 0.9`, BIC picks
  about 9 clusters, not 16: 12 items per scale leave enough noise to merge
  neighbouring types.
* **Near the cut-off, typing is a coin flip.** About half the people change at
  least one letter on retest at `w = 0`, consistent with the MBTI's reported
  retest instability. The Bayesian posterior is calibrated (stated 70% is right
  about 70% of the time), so it flags exactly those people.
* **Longer tests help scoring more than clustering.** On the continuum, going from
  2 to 36 items per scale lifts Bayesian accuracy from 38% to 77%, but k-means
  ARI only from 0.12 to 0.32 (`docs/data/sweep.json`).

Caveat: with the US type frequencies, the `w = 0` trait distribution is no
longer exactly Gaussian (more people on one side of each cut), which is why
BIC prefers 3 rather than 1 components there.

## Run it

```bash
pip install -r requirements.txt
python scripts/run_scenarios.py   # 8 scenarios -> docs/data/scenario_*.json  (~1 min)
python scripts/run_sweep.py       # sweeps over w and test length -> docs/data/sweep.json  (~3 min)
python -m pytest -q tests
python -m http.server 8000 --directory docs   # then open http://localhost:8000
```

## Layout

```
mbti_sim/
  types.py      16 types as corners of a 4-D hypercube, type table, priors
  items.py      48-item bank (statements written for this project) and IRT parameters
  model.py      generative model: type -> latent traits -> Likert answers (+ retest)
  bayes.py      grid posterior over traits and types, calibration table
  scoring.py    classical keyed sum score
  analysis.py   single-cell-style pipeline: PCA, varimax, UMAP, t-SNE, clustering, BIC
scripts/        run_scenarios.py, run_sweep.py
tests/          model sanity checks (calibration, recovery of the four scales)
docs/           interactive page + generated data
```

## What this does not model

* Items cross-loading on several traits, response styles such as acquiescence
  (`acquiescence_sd` in `model.respond` adds one), correlated traits, and the
  official MBTI's forced-choice format.
* The single-cell analogy is loose: no library size, dropout or batch effects,
  and every "gene" measures exactly one trait.
* The item statements are original to this project; they are not items from
  the official MBTI instrument.
