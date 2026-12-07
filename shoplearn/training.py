"""Q-learning that can stop after any day and continue later exactly where it was.

The loop in ``train`` is the loop of ``lab08_core.run_q_learning``, line for line, except that
everything it keeps between days lives in a ``TrainerState`` instead of local variables. Running
it for A days and then for B more days therefore performs the very same floating-point
operations, in the same order, as running it for A + B days in one go.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask

from . import GAMMA
from .learners import epsilon_greedy, q_update

DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


@dataclass(frozen=True)
class Settings:
    """What defines one learning run. Fixed for the whole life of a checkpoint.

    Attributes:
        fee: Delivery fee, ``ShopParams.order_fixed_cost`` (tenge, integer >= 0).
        seed: Seed of the run (integer >= 0); spawns the demand and exploration streams.
        alpha: Step size of a pair's first update, in (0, 1].
        half_life: Visits after which a pair's step size has halved; ``inf`` keeps it constant.
        epsilon: Probability of a random legal order, in [0, 1].
    """

    fee: int
    seed: int
    alpha: float = DEFAULT_ALPHA
    half_life: float = DEFAULT_HALF_LIFE
    epsilon: float = DEFAULT_EPSILON

    def __post_init__(self) -> None:
        """Reject settings outside the ranges the program accepts."""
        for name in ("fee", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha!r}")
        if math.isnan(self.half_life) or self.half_life <= 0.0:
            raise ValueError(f"half-life must be > 0 (inf allowed), got {self.half_life!r}")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {self.epsilon!r}")

    def params(self) -> ShopParams:
        """The shop these settings train on (the lecture shop with this delivery fee)."""
        return ShopParams(order_fixed_cost=self.fee)


@dataclass
class TrainerState:
    """Everything the next training day depends on, plus the count of days already trained.

    Attributes:
        settings: The run's settings.
        q: Action values, shape ``(11, 11)``; ``-inf`` on orders that do not fit.
        visits: Updates made so far to each (state, action) pair (sets the step size).
        state: Stock on the shelf this morning (the agent's current observation).
        env: ``InventoryEnv.get_state()``: stock, day within the 100-day episode, demand RNG.
        agent_rng: ``bit_generator.state`` of the exploration generator.
        days_trained: Days trained over all sessions.
    """

    settings: Settings
    q: np.ndarray
    visits: np.ndarray
    state: int
    env: dict[str, Any]
    agent_rng: dict[str, Any]
    days_trained: int


def _restore_rng(state: dict[str, Any]) -> np.random.Generator:
    """A generator whose bit generator is in ``state`` (a ``bit_generator.state`` dict)."""
    rng = np.random.default_rng(0)
    rng.bit_generator.state = state
    return rng


def start(settings: Settings) -> TrainerState:
    """The state before day one, set up exactly as ``run_q_learning`` sets it up."""
    params = settings.params()
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = InventoryEnv(params)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    visits = np.zeros(mask.shape)
    state, _ = env.reset(seed=env_seed)
    return TrainerState(settings, q, visits, int(state), env.get_state(),
                        agent_rng.bit_generator.state, 0)


def train(trainer: TrainerState, days: int) -> TrainerState:
    """Continue training for ``days`` more days and return the new state.

    The argument is not modified, so a caller that fails later (for example while writing the
    checkpoint) still holds the state it started from.

    Raises:
        ValueError: If ``days`` is not a positive integer.
    """
    if isinstance(days, bool) or not isinstance(days, int) or days < 1:
        raise ValueError(f"days must be an integer >= 1, got {days!r}")
    s = trainer.settings
    params = s.params()
    env = InventoryEnv(params)
    env.set_state(trainer.env)
    agent_rng = _restore_rng(trainer.agent_rng)
    mask = legal_mask(params)
    q = trainer.q.copy()
    visits = trainer.visits.copy()
    state = trainer.state
    # From here on: the body of lab08_core.run_q_learning, unchanged.
    for _ in range(days):
        action = int(epsilon_greedy(q, state, s.epsilon, mask, agent_rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = s.alpha / (1.0 + visits[state, action] / s.half_life)
        visits[state, action] += 1
        q_update(q, state, action, reward, next_state, step, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()  # seed=None keeps the demand stream going
    return TrainerState(s, q, visits, int(state), env.get_state(),
                        agent_rng.bit_generator.state, trainer.days_trained + days)
