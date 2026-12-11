"""Generative model: type -> latent traits -> Likert responses.

    t      ~ Categorical(pi)                      one of 16 types
    theta_d | t_d ~ N(t_d * m, s^2) truncated to the side sign(t_d)
    X_j | theta ~ graded response model on theta_{scale(j)}

with m = sqrt(w), s = sqrt(1 - w) for a "bimodality" w in [0, 1).

w = 0 gives each trait a plain standard normal (a continuum: the type is only
the side of zero a person falls on). As w -> 1 the two halves of each trait
pull apart into tight lumps at +/-1 and the 16 types become separate islands.
Because the truncation keeps theta_d on the side of its type, the true type is
always sign(theta), in every scenario.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import truncnorm

from .items import ItemBank
from .types import SIGNS, prior_weights, type_index


def latent_params(bimodality: float) -> tuple[float, float]:
    if not 0.0 <= bimodality < 1.0:
        raise ValueError("bimodality must be in [0, 1)")
    return float(np.sqrt(bimodality)), float(np.sqrt(1.0 - bimodality))


def sample_latent(n: int, bimodality: float, prior: str, rng: np.random.Generator):
    """Draw true types and latent traits for n people."""
    m, s = latent_params(bimodality)
    types = rng.choice(16, size=n, p=prior_weights(prior))
    signs = SIGNS[types]                                   # (n, 4)
    # |theta| ~ N(m, s^2) truncated to (0, inf)
    mag = truncnorm.rvs((0.0 - m) / s, np.inf, loc=m, scale=s,
                        size=(n, 4), random_state=rng)
    theta = signs * mag
    assert np.all(type_index(theta) == types)
    return types, theta


def category_probs(theta_scale: np.ndarray, bank: ItemBank, items: np.ndarray | None = None):
    """P(X_j = c | theta) for c = 1..7.

    theta_scale : array (..., J) of the latent value relevant to each item,
                  or broadcastable to it.
    Returns array (..., J, 7).
    """
    idx = slice(None) if items is None else items
    a = bank.a[idx]
    k = bank.key[idx]
    tau = bank.thresholds[idx]                              # (J, 6)
    eta = a[..., :, None] * (k[..., :, None] * theta_scale[..., None] - tau)
    p_ge = 1.0 / (1.0 + np.exp(-eta))                       # P(X >= c), c = 2..7
    ones = np.ones(p_ge.shape[:-1] + (1,))
    zeros = np.zeros(p_ge.shape[:-1] + (1,))
    cum = np.concatenate([ones, p_ge, zeros], axis=-1)      # P(X >= c), c = 1..8
    return np.clip(cum[..., :-1] - cum[..., 1:], 1e-12, 1.0)


def respond(theta: np.ndarray, bank: ItemBank, rng: np.random.Generator,
            acquiescence_sd: float = 0.0) -> np.ndarray:
    """Sample a Likert response matrix (n, J) with values 1..7.

    acquiescence_sd adds a person-level tendency to agree with everything,
    a response style the 4-scale model does not include (default off).
    """
    n = theta.shape[0]
    th = theta[:, bank.scale]                               # (n, J)
    if acquiescence_sd > 0:
        th = th + bank.key[None, :] * rng.normal(0, acquiescence_sd, (n, 1))
    p = category_probs(th, bank)                            # (n, J, 7)
    u = rng.random(p.shape[:-1] + (1,))
    return (u > np.cumsum(p, axis=-1)).sum(axis=-1) + 1


@dataclass
class Population:
    types: np.ndarray     # (n,) true type index
    theta: np.ndarray     # (n, 4) latent traits
    X: np.ndarray         # (n, J) responses, first sitting
    X_retest: np.ndarray  # (n, J) responses, second sitting, same theta
    bimodality: float
    prior: str


def simulate(n: int, bank: ItemBank, bimodality: float, prior: str = "uniform",
             seed: int = 0, acquiescence_sd: float = 0.0) -> Population:
    rng = np.random.default_rng(seed)
    types, theta = sample_latent(n, bimodality, prior, rng)
    X = respond(theta, bank, rng, acquiescence_sd)
    X2 = respond(theta, bank, rng, acquiescence_sd)
    return Population(types, theta, X, X2, bimodality, prior)
