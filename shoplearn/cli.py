"""Command line: ``python -m shoplearn {train,evaluate,compare}``.

Every expected failure (bad argument, missing or damaged checkpoint, a resume whose settings
do not match) ends with a one-line message on standard error, a non-zero exit code, no
traceback, and no file written.

Exit codes: 0 success, 1 checkpoint or I/O problem, 2 bad command line or mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np

from lab08_core import (compare_strategies, greedy_policy, legal_mask, run_value_iteration,
                        score_policy)

from . import GAMMA
from .checkpoint import CheckpointError, load, save
from .learners import bellman_backup, epsilon_greedy, q_update
from .training import (DEFAULT_ALPHA, DEFAULT_EPSILON, DEFAULT_HALF_LIFE, Settings, start,
                       train)

PROG = "shoplearn"


class UsageError(Exception):
    """A command line that asks for something the program will not do (exit code 2)."""


# ---------------------------------------------------------------------- argument value types


def _int_at_least(low: int):
    def parse(text: str) -> int:
        try:
            value = int(text, 10)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
        if value < low:
            raise argparse.ArgumentTypeError(f"must be >= {low}, got {value}")
        return value
    parse.__name__ = f"integer >= {low}"
    return parse


def _number(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("NaN is not allowed")
    return value


def _alpha(text: str) -> float:
    value = _number(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def _half_life(text: str) -> float:
    value = _number(text)
    if value <= 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0 (or inf), got {text}")
    return value


def _epsilon(text: str) -> float:
    value = _number(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


non_negative_int = _int_at_least(0)
positive_int = _int_at_least(1)
at_least_two = _int_at_least(2)


def build_parser() -> argparse.ArgumentParser:
    """The argument parser (exposed for the tests)."""
    parser = argparse.ArgumentParser(
        prog=f"python -m {PROG}",
        description="Q-learning for the Lab 07 shop, with checkpoints that resume exactly.")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p_train = sub.add_parser("train", help="train (or resume training) and write a checkpoint")
    p_train.add_argument("--fee", type=non_negative_int, required=True,
                         help="delivery fee, order_fixed_cost (integer >= 0)")
    p_train.add_argument("--days", type=positive_int, required=True,
                         help="days to train in this run (integer >= 1)")
    p_train.add_argument("--seed", type=non_negative_int, required=True,
                         help="seed of the run (integer >= 0)")
    p_train.add_argument("--out", required=True, metavar="FILE",
                         help="checkpoint to write (may be the --resume file)")
    p_train.add_argument("--resume", metavar="FILE", help="checkpoint to continue from")
    p_train.add_argument("--alpha", type=_alpha, default=None,
                         help=f"first step size in (0, 1], default {DEFAULT_ALPHA}")
    p_train.add_argument("--half-life", type=_half_life, default=None, dest="half_life",
                         help=f"step-size half-life in visits, > 0 or inf, "
                              f"default {DEFAULT_HALF_LIFE:g}")
    p_train.add_argument("--epsilon", type=_epsilon, default=None,
                         help=f"exploration rate in [0, 1], default {DEFAULT_EPSILON}")

    p_eval = sub.add_parser("evaluate", help="score the greedy policy of a checkpoint (JSON)")
    p_eval.add_argument("file", metavar="FILE", help="checkpoint written by train")

    p_cmp = sub.add_parser("compare", help="run the three routes of Lab 07 (JSON)")
    p_cmp.add_argument("--fee", type=non_negative_int, required=True,
                       help="delivery fee (integer >= 0)")
    p_cmp.add_argument("--days", type=positive_int, required=True,
                       help="days of Q-learning per seed (integer >= 1)")
    p_cmp.add_argument("--n-seeds", type=at_least_two, required=True, dest="n_seeds",
                       help="number of seeds 0..K-1 (integer >= 2)")
    return parser


# ---------------------------------------------------------------------------------- commands


def _same(given: float, saved: float) -> bool:
    return given == saved  # exact: 0.50 and 0.5 are the same number, 0.5000001 is not


def _settings_for_resume(args: argparse.Namespace, saved: Settings) -> Settings:
    """Check the command line against the checkpoint's settings; return the saved ones."""
    problems = []
    if args.fee != saved.fee:
        problems.append(f"--fee {args.fee} but the checkpoint was trained with fee {saved.fee}")
    if args.seed != saved.seed:
        problems.append(f"--seed {args.seed} but the checkpoint has seed {saved.seed}")
    for flag, given, value in (("--alpha", args.alpha, saved.alpha),
                               ("--half-life", args.half_life, saved.half_life),
                               ("--epsilon", args.epsilon, saved.epsilon)):
        if given is not None and not _same(given, value):
            problems.append(f"{flag} {given:g} but the checkpoint has {value:g}")
    if problems:
        raise UsageError("resume does not match the checkpoint: " + "; ".join(problems))
    return saved


def cmd_train(args: argparse.Namespace) -> dict[str, Any]:
    """``train``: start or resume, train ``--days`` days, write ``--out``."""
    if args.resume is not None:
        trainer = load(args.resume)
        _settings_for_resume(args, trainer.settings)
    else:
        trainer = start(Settings(
            fee=args.fee, seed=args.seed,
            alpha=DEFAULT_ALPHA if args.alpha is None else args.alpha,
            half_life=DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
            epsilon=DEFAULT_EPSILON if args.epsilon is None else args.epsilon))
    trainer = train(trainer, args.days)
    try:
        save(trainer, args.out)
    except OSError as exc:
        raise CheckpointError(f"cannot write {args.out!r}: {exc.strerror or exc}") from exc
    print(f"trained {args.days} days (total {trainer.days_trained}), wrote {args.out}",
          file=sys.stderr)
    return {}


def q_sha256(q: np.ndarray) -> str:
    """The fingerprint of a Q-table that ``evaluate`` prints (as the lab defines it)."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def evaluate(trainer) -> dict[str, Any]:
    """The ``evaluate`` report of a trainer state, as a dict."""
    s = trainer.settings
    params = s.params()
    policy = greedy_policy(trainer.q, legal_mask(params))
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    return {
        "days_trained": trainer.days_trained,
        "fee": s.fee,
        "seed": s.seed,
        "alpha": s.alpha,
        "half_life": "inf" if math.isinf(s.half_life) else s.half_life,
        "epsilon": s.epsilon,
        "gamma": GAMMA,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(trainer.q),
    }


def cmd_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    """``evaluate``: load a checkpoint and report on its greedy policy."""
    return evaluate(load(args.file))


def cmd_compare(args: argparse.Namespace) -> dict[str, Any]:
    """``compare``: the three routes of Lab 07 on one shop, seeds 0..K-1."""
    params = Settings(fee=args.fee, seed=0).params()
    cmp = compare_strategies(params, GAMMA, backup=bellman_backup,
                             choose_action=epsilon_greedy, update=q_update,
                             q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    routes = [{k: v for k, v in row.items() if k != "seconds_per_run"}  # timing is not
              for row in cmp.rows()]                                    # deterministic
    return {"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
            "optimum": cmp.optimum, "routes": routes}


COMMANDS = {"train": cmd_train, "evaluate": cmd_evaluate, "compare": cmd_compare}


def _fail(message: str, code: int) -> int:
    print(f"{PROG}: error: {message}", file=sys.stderr)
    return code


def main(argv: Sequence[str] | None = None) -> int:
    """Run the program; return the exit code."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # argparse already printed usage and the reason
        return int(exc.code or 0)
    try:
        report = COMMANDS[args.command](args)
    except UsageError as exc:
        return _fail(str(exc), 2)
    except CheckpointError as exc:
        return _fail(str(exc), 1)
    except OSError as exc:
        where = f" {exc.filename!r}" if exc.filename else ""
        return _fail(f"cannot write{where}: {exc.strerror or exc}", 1)
    except KeyboardInterrupt:
        return _fail("interrupted; nothing was written", 130)
    except Exception as exc:  # a bug: still no traceback unless asked for
        if os.environ.get("SHOPLEARN_DEBUG"):
            raise
        return _fail(f"internal error ({type(exc).__name__}: {exc}); "
                     f"rerun with SHOPLEARN_DEBUG=1 for details", 3)
    if report:
        print(json.dumps(report, allow_nan=False))
    return 0
