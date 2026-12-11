"""Bayesian scoring of a questionnaire.

Prior        p(type) = pi_type,   p(theta_d | t_d) as in model.py
Likelihood   p(x | theta) = prod_j GRM(x_j | theta_{scale(j)})
Posterior    p(type | x)  ∝  pi_type * prod_d  L_d(t_d)
             L_d(+/-) = ∫ p(theta_d | t_d = +/-) prod_{j in d} p(x_j | theta_d) dtheta_d

Each one-dimensional integral is done on a fixed grid. Because every item
loads on one scale, the 4-D problem splits into four 1-D ones joined only
through the type prior pi.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .items import ItemBank
from .model import category_probs, latent_params
from .types import SIGNS, prior_weights

GRID = np.arange(-4.0 + 0.025, 4.0, 0.05)  # 160 points, none exactly at 0


def log_prior_on_grid(bimodality: float) -> tuple[np.ndarray, np.ndarray]:
    """log p(theta_g | t_d = +) and log p(theta_g | t_d = -), normalised on GRID."""
    m, s = latent_params(bimodality)
    out = []
    for sign in (+1, -1):
        logp = -0.5 * ((GRID - sign * m) / s) ** 2
        logp = np.where(np.sign(GRID) == sign, logp, -np.inf)
        out.append(logp - logsumexp(logp))
    return out[0], out[1]


def grid_loglik(X: np.ndarray, bank: ItemBank, answered: np.ndarray | None = None) -> np.ndarray:
    """LL[n, d, g] = sum over answered items of scale d of log p(x_nj | theta = GRID[g])."""
    n = X.shape[0]
    logp = np.log(category_probs(GRID[:, None], bank))     # (G, J, 7)
    LL = np.zeros((n, 4, GRID.size))
    for j in range(bank.n_items):
        lj = logp[:, j, :][:, np.clip(X[:, j], 1, 7) - 1].T  # (n, G)
        if answered is not None:
            lj = lj * answered[:, j:j + 1]
        LL[:, bank.scale[j], :] += lj
    return LL


@dataclass
class Posterior:
    type_prob: np.ndarray   # (n, 16)
    map_type: np.ndarray    # (n,)
    map_prob: np.ndarray    # (n,)
    letter_prob: np.ndarray  # (n, 4) P(theta_d > 0 | x)
    theta_mean: np.ndarray  # (n, 4) posterior mean of theta


def posterior(X: np.ndarray, bank: ItemBank, bimodality: float, prior: str = "uniform",
              answered: np.ndarray | None = None) -> Posterior:
    LL = grid_loglik(X, bank, answered)                     # (n, 4, G)
    lp_pos, lp_neg = log_prior_on_grid(bimodality)
    logL_pos = logsumexp(LL + lp_pos, axis=-1)              # (n, 4)
    logL_neg = logsumexp(LL + lp_neg, axis=-1)
    # log p(type | x) up to a constant
    lt = np.log(prior_weights(prior))[None, :] + np.zeros((X.shape[0], 16))
    for d in range(4):
        lt += np.where(SIGNS[None, :, d] > 0, logL_pos[:, d:d + 1], logL_neg[:, d:d + 1])
    lt -= logsumexp(lt, axis=1, keepdims=True)
    tp = np.exp(lt)
    letter = np.stack([tp[:, SIGNS[:, d] > 0].sum(1) for d in range(4)], axis=1)
    # posterior mean of theta_d: mix the two one-sided posteriors by P(letter)
    post_pos = np.exp(LL + lp_pos - logL_pos[..., None])
    post_neg = np.exp(LL + lp_neg - logL_neg[..., None])
    mean = letter * (post_pos @ GRID) + (1 - letter) * (post_neg @ GRID)
    return Posterior(tp, tp.argmax(1), tp.max(1), letter, mean)


def calibration(prob: np.ndarray, correct: np.ndarray, bins: int = 10) -> list[dict]:
    """Reliability table: within each probability bin, how often was the guess right?"""
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (prob >= lo) & (prob < hi if hi < 1 else prob <= hi)
        if sel.sum() == 0:
            continue
        out.append({"lo": round(lo, 2), "hi": round(hi, 2), "n": int(sel.sum()),
                    "pred": round(float(prob[sel].mean()), 4),
                    "obs": round(float(correct[sel].mean()), 4)})
    return out
