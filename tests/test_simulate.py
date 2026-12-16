import numpy as np

from cauac.decision import ANSWER, CLARIFY, DEFER
from cauac.simulate import simulate_user

P = [0.6, 0.3, 0.1]


def run(decision, label, probs=P):
    r = simulate_user(np.array([decision]), np.array([probs]), np.array([label]))
    return r["success_rate"], r["mean_extra_turns"]


def test_simulate_rules():
    assert run(ANSWER, 0) == (1.0, 0.0)
    assert run(ANSWER, 1) == (0.0, 0.0)
    assert run(CLARIFY, 1) == (1.0, 1.0)
    assert run(CLARIFY, 2) == (0.0, 1.0)
    assert run(DEFER, 0) == (0.0, 1.0)
    assert run(DEFER, -1) == (1.0, 0.0)
    assert run(ANSWER, -1) == (0.0, 0.0)
    assert run(CLARIFY, -1) == (0.0, 1.0)


def test_simulate_means():
    d = np.array([ANSWER, DEFER])
    r = simulate_user(d, np.array([P, P]), np.array([0, 0]))
    assert r == {"success_rate": 0.5, "mean_extra_turns": 0.5}
