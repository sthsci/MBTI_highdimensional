"""Classical scoring: keyed sum per scale, then take the sign."""
from __future__ import annotations

import numpy as np

from .items import ItemBank
from .types import type_index


def scale_scores(X: np.ndarray, bank: ItemBank) -> np.ndarray:
    """S[n, d] = sum over items of scale d of key_j * (x_j - 4), centred at the midpoint."""
    centred = (X - 4) * bank.key[None, :]
    return np.stack([centred[:, bank.scale == d].sum(1) for d in range(4)], axis=1)


def sum_score_type(X: np.ndarray, bank: ItemBank) -> np.ndarray:
    """Type index from the signs of the scale scores.

    A tie (score exactly 0) goes to the second letter (I, N, F, P), the old
    hand-scoring convention. type_index already maps 0 to the second letter.
    """
    return type_index(scale_scores(X, bank))
