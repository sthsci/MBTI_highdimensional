"""The 16 MBTI types as corners of a 4-D hypercube.

Each of the four scales has a positive and a negative pole. A latent trait
value theta_d > 0 means the first letter of the pair, theta_d < 0 the second:

    d = 0   E (+)  /  I (-)
    d = 1   S (+)  /  N (-)
    d = 2   T (+)  /  F (-)
    d = 3   J (+)  /  P (-)

A type index packs the four letters as bits (1 = second letter):
    index = 8*bit_EI + 4*bit_SN + 2*bit_TF + bit_JP
so index 0 is ESTJ and index 15 is INFP.
"""
from __future__ import annotations

import numpy as np

SCALES = ["EI", "SN", "TF", "JP"]
POS = "ESTJ"  # letters for theta > 0
NEG = "INFP"  # letters for theta < 0

# signs[k, d] = +1 / -1 : the pole of scale d for type index k
SIGNS = np.array(
    [[1 - 2 * ((k >> (3 - d)) & 1) for d in range(4)] for k in range(16)], dtype=int
)
NAMES = ["".join(POS[d] if SIGNS[k, d] > 0 else NEG[d] for d in range(4)) for k in range(16)]

# The conventional MBTI "type table" (rows IJ, IP, EP, EJ; columns ST, SF, NF, NT).
TYPE_TABLE = [
    ["ISTJ", "ISFJ", "INFJ", "INTJ"],
    ["ISTP", "ISFP", "INFP", "INTP"],
    ["ESTP", "ESFP", "ENFP", "ENTP"],
    ["ESTJ", "ESFJ", "ENFJ", "ENTJ"],
]

# Approximate US type frequencies (%) as commonly cited from the MBTI Manual
# (3rd ed., 1998). Used only as an optional, non-uniform prior.
US_FREQ_PCT = {
    "ISTJ": 11.6, "ISFJ": 13.8, "INFJ": 1.5, "INTJ": 2.1,
    "ISTP": 5.4, "ISFP": 8.8, "INFP": 4.4, "INTP": 3.3,
    "ESTP": 4.3, "ESFP": 8.5, "ENFP": 8.1, "ENTP": 3.2,
    "ESTJ": 8.7, "ESFJ": 12.3, "ENFJ": 2.5, "ENTJ": 1.8,
}


def type_index(signs: np.ndarray) -> np.ndarray:
    """Map an (n, 4) array of +/-1 (or of real values, by sign) to type indices."""
    bits = (np.asarray(signs) <= 0).astype(int)
    return bits[:, 0] * 8 + bits[:, 1] * 4 + bits[:, 2] * 2 + bits[:, 3]


def prior_weights(kind: str = "uniform") -> np.ndarray:
    """Prior probability of each of the 16 type indices."""
    if kind == "uniform":
        w = np.ones(16)
    elif kind == "us":
        w = np.array([US_FREQ_PCT[n] for n in NAMES], dtype=float)
    else:
        raise ValueError(f"unknown prior kind {kind!r}")
    return w / w.sum()
