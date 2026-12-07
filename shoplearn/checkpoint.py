"""Saving and loading a ``TrainerState`` as a JSON checkpoint.

Layout of a checkpoint file (version 1)::

    {"format": "shoplearn-checkpoint", "version": 1, "sha256": "<hex>", "payload": {...}}

``sha256`` is the SHA-256 of the payload serialised canonically (sorted keys, no spaces), so a
file that was truncated or edited by hand is rejected instead of silently continuing from
wrong numbers. Floats are written with Python's shortest round-trip ``repr``, so every value of
the Q-table reads back bit for bit. ``-inf`` (an order that does not fit) is written as
``null``, and an infinite half-life as the string ``"inf"``, so the file is strict JSON.

Files are written atomically: to a temporary file in the same folder, then renamed over the
target. A failure part-way leaves the old file (or no file) in place.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, legal_mask

from . import GAMMA
from .training import Settings, TrainerState

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(Exception):
    """A checkpoint that is missing, unreadable, damaged or of an unknown version."""


def _canonical(payload: dict[str, Any]) -> bytes:
    """The bytes the checksum is computed over."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _encode_q(q: np.ndarray) -> list[list[float | None]]:
    """Q-table rows as lists; ``-inf`` becomes ``None``."""
    return [[None if math.isinf(x) and x < 0 else float(x) for x in row] for row in q.tolist()]


def _encode_half_life(half_life: float) -> float | str:
    return "inf" if math.isinf(half_life) else half_life


def to_payload(trainer: TrainerState) -> dict[str, Any]:
    """The plain-JSON payload of a checkpoint."""
    s = trainer.settings
    return {
        "settings": {"fee": s.fee, "seed": s.seed, "alpha": s.alpha,
                     "half_life": _encode_half_life(s.half_life), "epsilon": s.epsilon,
                     "gamma": GAMMA},
        "days_trained": trainer.days_trained,
        "q": _encode_q(trainer.q),
        "visits": [[int(x) for x in row] for row in trainer.visits.tolist()],
        "state": trainer.state,
        "env": trainer.env,
        "agent_rng": trainer.agent_rng,
    }


def dumps(trainer: TrainerState) -> str:
    """The full checkpoint document as text."""
    payload = to_payload(trainer)
    doc = {"format": FORMAT, "version": VERSION,
           "sha256": hashlib.sha256(_canonical(payload)).hexdigest(), "payload": payload}
    return json.dumps(doc, indent=1, allow_nan=False) + "\n"


def save(trainer: TrainerState, path: str | os.PathLike[str]) -> None:
    """Write the checkpoint to ``path`` atomically (temporary file, then rename).

    Raises:
        OSError: If the file cannot be written; ``path`` is then left as it was.
    """
    target = Path(path)
    text = dumps(trainer)
    directory = target.parent if str(target.parent) else Path(".")
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# ------------------------------------------------------------------------------------- loading


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise CheckpointError(message)


def _int(value: Any, name: str, low: int = 0) -> int:
    _require(isinstance(value, int) and not isinstance(value, bool) and value >= low,
             f"{name} must be an integer >= {low}")
    return value


def _float(value: Any, name: str) -> float:
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value), f"{name} must be a finite number")
    return float(value)


def _settings(raw: Any) -> Settings:
    _require(isinstance(raw, dict), "settings missing")
    half_life_raw = raw.get("half_life")
    half_life = math.inf if half_life_raw == "inf" else _float(half_life_raw, "half_life")
    _require(raw.get("gamma") == GAMMA, f"gamma must be {GAMMA}")
    try:
        return Settings(fee=_int(raw.get("fee"), "fee"), seed=_int(raw.get("seed"), "seed"),
                        alpha=_float(raw.get("alpha"), "alpha"), half_life=half_life,
                        epsilon=_float(raw.get("epsilon"), "epsilon"))
    except ValueError as exc:
        raise CheckpointError(str(exc)) from exc


def from_payload(payload: Any) -> TrainerState:
    """Rebuild a ``TrainerState`` from a payload, checking every field.

    Raises:
        CheckpointError: If any field is missing or out of range.
    """
    _require(isinstance(payload, dict), "payload is not an object")
    settings = _settings(payload.get("settings"))
    params = settings.params()
    mask = legal_mask(params)
    shape = mask.shape

    raw_q, raw_visits = payload.get("q"), payload.get("visits")
    _require(isinstance(raw_q, list) and len(raw_q) == shape[0]
             and all(isinstance(r, list) and len(r) == shape[1] for r in raw_q),
             f"q must be a {shape[0]}x{shape[1]} table")
    _require(isinstance(raw_visits, list) and len(raw_visits) == shape[0]
             and all(isinstance(r, list) and len(r) == shape[1] for r in raw_visits),
             f"visits must be a {shape[0]}x{shape[1]} table")
    q = np.empty(shape)
    visits = np.zeros(shape)
    for s in range(shape[0]):
        for a in range(shape[1]):
            if mask[s, a]:
                q[s, a] = _float(raw_q[s][a], f"q[{s}][{a}]")
                visits[s, a] = _int(raw_visits[s][a], f"visits[{s}][{a}]")
            else:
                _require(raw_q[s][a] is None, f"q[{s}][{a}] is an illegal order and must be null")
                _require(raw_visits[s][a] == 0, f"visits[{s}][{a}] is an illegal order")
                q[s, a] = -np.inf

    state = _int(payload.get("state"), "state")
    _require(state <= params.capacity, "state is outside the shelf")
    days = _int(payload.get("days_trained"), "days_trained", low=1)
    _require(int(visits.sum()) == days, "visits do not add up to days_trained")

    env_state = payload.get("env")
    try:
        InventoryEnv(params).set_state(env_state)
    except ValueError as exc:
        raise CheckpointError(f"shop state: {exc}") from exc
    _require(env_state.get("stock") == state and env_state.get("rng") is not None,
             "shop state does not match the agent's state")

    agent_rng = payload.get("agent_rng")
    try:
        _require(isinstance(agent_rng, dict) and agent_rng.get("bit_generator") == "PCG64",
                 "agent_rng must be a PCG64 state")
        np.random.default_rng(0).bit_generator.state = agent_rng
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise CheckpointError(f"agent_rng: {exc}") from exc

    return TrainerState(settings, q, visits, state, env_state, agent_rng, days)


def loads(text: str) -> TrainerState:
    """Parse and verify a checkpoint document.

    Raises:
        CheckpointError: If it is not valid JSON, not a shoplearn checkpoint, of another
            version, fails its checksum, or holds out-of-range values.
    """
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CheckpointError(f"not valid JSON (truncated or damaged?): {exc.msg} "
                              f"at line {exc.lineno}") from exc
    _require(isinstance(doc, dict) and doc.get("format") == FORMAT,
             "not a shoplearn checkpoint")
    version = doc.get("version")
    _require(version == VERSION,
             f"checkpoint format version {version!r} is not supported (this program reads "
             f"version {VERSION})")
    payload = doc.get("payload")
    _require(isinstance(payload, dict), "payload missing")
    try:
        digest = hashlib.sha256(_canonical(payload)).hexdigest()
    except ValueError as exc:  # NaN or Infinity sneaked into the payload
        raise CheckpointError(f"payload holds a non-finite number: {exc}") from exc
    _require(doc.get("sha256") == digest, "checksum mismatch: the file was damaged or edited")
    return from_payload(payload)


def load(path: str | os.PathLike[str]) -> TrainerState:
    """Read and verify the checkpoint at ``path``.

    Raises:
        CheckpointError: If the file is missing, unreadable, damaged or of another version.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise CheckpointError(f"checkpoint {str(path)!r} does not exist") from exc
    except IsADirectoryError as exc:
        raise CheckpointError(f"checkpoint {str(path)!r} is a directory") from exc
    except UnicodeDecodeError as exc:
        raise CheckpointError(f"checkpoint {str(path)!r} is not a text file") from exc
    except OSError as exc:
        raise CheckpointError(f"cannot read checkpoint {str(path)!r}: {exc.strerror}") from exc
    try:
        return loads(text)
    except CheckpointError as exc:
        raise CheckpointError(f"checkpoint {str(path)!r}: {exc}") from exc
