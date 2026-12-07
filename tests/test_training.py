"""The part that remembers: fresh training matches run_q_learning, and resuming is exact."""

import math

import numpy as np
import pytest

import lab08_core as core
from shoplearn import GAMMA, training
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import Settings, start, train


def reference_q(settings: Settings, days: int) -> np.ndarray:
    """The table run_q_learning ends with, captured through the update callback."""
    seen = {}

    def update(q, *args):
        seen["q"] = q
        q_update(q, *args)

    core.run_q_learning(settings.params(), GAMMA, days, settings.seed, epsilon_greedy, update,
                        alpha=settings.alpha, alpha_half_life=settings.half_life,
                        epsilon=settings.epsilon)
    return seen["q"]


def same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


SETTINGS = [
    Settings(fee=0, seed=0),
    Settings(fee=200, seed=7),
    Settings(fee=50, seed=3, alpha=0.1, half_life=math.inf, epsilon=0.05),
    Settings(fee=500, seed=11, alpha=1.0, half_life=5.0, epsilon=1.0),
    Settings(fee=120, seed=2, epsilon=0.0),
]


@pytest.mark.parametrize("settings", SETTINGS, ids=str)
@pytest.mark.parametrize("days", [1, 99, 100, 101, 1234])
def test_fresh_training_equals_run_q_learning(settings, days):
    assert same_bits(train(start(settings), days).q, reference_q(settings, days))


@pytest.mark.parametrize("settings", SETTINGS[:3], ids=str)
@pytest.mark.parametrize("a,b", [(1, 1), (1, 499), (99, 1), (100, 100), (100, 1),
                                 (250, 750), (337, 663), (999, 1)])
def test_a_then_b_equals_a_plus_b(settings, a, b):
    """The core promise of the lab, including splits on and around the 100-day boundary."""
    whole = train(start(settings), a + b)
    split = train(train(start(settings), a), b)
    assert same_bits(split.q, whole.q)
    assert same_bits(split.visits, whole.visits)
    assert split.state == whole.state
    assert split.env == whole.env
    assert split.agent_rng == whole.agent_rng
    assert split.days_trained == whole.days_trained == a + b


def test_many_small_sessions_equal_one_long_one():
    settings = Settings(fee=200, seed=5)
    trainer = start(settings)
    for days in (1, 2, 3, 97, 1, 100, 196):
        trainer = train(trainer, days)
    assert same_bits(trainer.q, reference_q(settings, 400))


def test_resume_does_not_replay_earlier_days(monkeypatch):
    """Continuing for B days draws exactly B actions, not A + B."""
    settings = Settings(fee=200, seed=1)
    trainer = train(start(settings), 700)
    calls = []

    def counting(*args):
        calls.append(1)
        return epsilon_greedy(*args)

    monkeypatch.setattr(training, "epsilon_greedy", counting)
    train(trainer, 50)
    assert len(calls) == 50


def test_train_does_not_modify_its_argument():
    trainer = train(start(Settings(fee=0, seed=0)), 10)
    q_before, env_before = trainer.q.copy(), dict(trainer.env)
    train(trainer, 10)
    assert same_bits(trainer.q, q_before) and trainer.env == env_before
    assert trainer.days_trained == 10


def test_same_input_same_output():
    s = Settings(fee=200, seed=9)
    assert same_bits(train(start(s), 800).q, train(start(s), 800).q)


def test_different_seeds_give_different_tables():
    a = train(start(Settings(fee=200, seed=0)), 500).q
    b = train(start(Settings(fee=200, seed=1)), 500).q
    assert not same_bits(a, b)


@pytest.mark.parametrize("kwargs", [
    {"fee": -1, "seed": 0}, {"fee": 0, "seed": -1}, {"fee": 0.5, "seed": 0},
    {"fee": 0, "seed": 0, "alpha": 0.0}, {"fee": 0, "seed": 0, "alpha": 1.5},
    {"fee": 0, "seed": 0, "half_life": 0.0}, {"fee": 0, "seed": 0, "half_life": math.nan},
    {"fee": 0, "seed": 0, "epsilon": -0.1}, {"fee": 0, "seed": 0, "epsilon": 1.1},
])
def test_settings_reject_out_of_range_values(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)


@pytest.mark.parametrize("days", [0, -5, True, 2.0])
def test_train_rejects_bad_day_counts(days):
    with pytest.raises(ValueError):
        train(start(Settings(fee=0, seed=0)), days)
