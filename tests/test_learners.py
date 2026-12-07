"""The three Lab 07 functions, checked by the supplied self-checks and a few edge cases."""

import numpy as np

import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_supplied_bellman_check_passes():
    core.check_bellman_backup(bellman_backup)


def test_supplied_bellman_check_passes_with_a_delivery_fee():
    core.check_bellman_backup(bellman_backup, core.ShopParams(order_fixed_cost=200))


def test_supplied_q_learning_check_passes():
    core.check_q_learning(epsilon_greedy, q_update)


def test_backup_marks_illegal_orders_minus_inf():
    params = core.ShopParams()
    p_next, reward = core.transition_model(params)
    mask = core.legal_mask(params)
    q = bellman_backup(p_next, reward, mask, np.zeros(params.n_states), 0.95)
    assert np.isneginf(q[~mask]).all()
    assert np.isfinite(q[mask]).all()


def test_greedy_ties_go_to_the_smaller_order():
    mask = core.legal_mask(core.ShopParams())
    q = np.where(mask, 0.0, -np.inf)
    rng = np.random.default_rng(0)
    assert epsilon_greedy(q, 4, 0.0, mask, rng) == 0


def test_value_iteration_with_our_backup_reaches_the_known_optimum_order():
    result = core.run_value_iteration(core.ShopParams(), 0.95, bellman_backup)
    # value iteration is the optimum, so no order-up-to level can beat it
    best_level = max(core.score_policy(core.ShopParams(), core.order_up_to_policy(
        core.ShopParams(), level), 0.95) for level in range(11))
    assert result.score >= best_level - 1e-6
