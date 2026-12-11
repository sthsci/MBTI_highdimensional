import numpy as np
import pytest

from mbti_sim import NAMES, SIGNS, make_item_bank, prior_weights, simulate, type_index
from mbti_sim import analysis as A
from mbti_sim.bayes import posterior
from mbti_sim.model import category_probs
from mbti_sim.scoring import sum_score_type

BANK = make_item_bank(12, seed=7)


def test_type_indexing_round_trips():
    assert np.array_equal(type_index(SIGNS), np.arange(16))
    assert NAMES[0] == "ESTJ" and NAMES[15] == "INFP" and len(set(NAMES)) == 16


@pytest.mark.parametrize("w", [0.0, 0.5, 0.9])
def test_true_type_is_sign_of_theta(w):
    pop = simulate(500, BANK, w, seed=1)
    assert np.array_equal(type_index(pop.theta), pop.types)


def test_category_probs_sum_to_one():
    p = category_probs(np.linspace(-3, 3, 13)[:, None], BANK)
    assert np.allclose(p.sum(-1), 1.0, atol=1e-6)


def test_no_answers_returns_prior():
    X = np.full((3, BANK.n_items), 4)
    post = posterior(X, BANK, 0.5, "us", answered=np.zeros_like(X, dtype=float))
    assert np.allclose(post.type_prob, prior_weights("us")[None, :])


@pytest.mark.parametrize("w", [0.0, 0.75])
def test_posterior_is_calibrated(w):
    pop = simulate(4000, BANK, w, seed=3)
    post = posterior(pop.X, BANK, w)
    acc = np.mean(post.map_type == pop.types)
    assert abs(post.map_prob.mean() - acc) < 0.03
    # Bayes with the right prior should not lose to the plain sum score
    assert acc >= np.mean(sum_score_type(pop.X, BANK) == pop.types) - 0.01


def test_varimax_recovers_four_scales():
    pop = simulate(2000, BANK, 0.0, seed=4)
    _, _, load = A.pca(A.standardise(pop.X), 10)
    rot = A.varimax(load[:, :4])
    best = np.abs(rot).argmax(1)
    for d in range(4):
        counts = np.bincount(best[BANK.scale == d], minlength=4)
        assert counts.max() == 12  # every item of a scale picks the same factor
    assert len({np.bincount(best[BANK.scale == d]).argmax() for d in range(4)}) == 4
