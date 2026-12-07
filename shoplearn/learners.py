"""The three learner functions from Lab 07, unchanged in behaviour.

* ``bellman_backup`` drives value iteration (it needs the model ``P``, ``R``).
* ``epsilon_greedy`` and ``q_update`` drive tabular Q-learning (samples only).

``lab08_core.check_bellman_backup`` and ``lab08_core.check_q_learning`` test them, and so does
``tests/test_learners.py``.
"""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray, v: np.ndarray,
                   gamma: float) -> np.ndarray:
    """One-step lookahead ``q[s, a] = R[s, a] + gamma * sum_s2 P[a, s, s2] * v[s2]``.

    Args:
        p_next: Transition table of shape ``(actions, states, states)``.
        reward: Expected rewards of shape ``(states, actions)``.
        mask: Legal (state, action) pairs, shape ``(states, actions)``.
        v: Current state values, shape ``(states,)``.
        gamma: Discount factor.

    Returns:
        ``q`` of shape ``(states, actions)``; orders that do not fit hold ``-inf``.
    """
    # p_next @ v sums over the NEXT state s2 -> (actions, states); transpose to (states, actions)
    expected_next = (p_next @ v).T
    q = reward + gamma * expected_next
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability ``epsilon`` a uniformly random legal order, otherwise the best legal one.

    Ties go to the smaller order, as in ``lab08_core.greedy_policy``.
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """One Q-learning step on ``q[state, action]``, in place.

    The shop has no end state (episodes are truncated, never terminated), so the target always
    bootstraps from the best legal value of the next state.
    """
    best_next = q[next_state, mask[next_state]].max()
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
