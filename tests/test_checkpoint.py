"""The checkpoint file: an exact round trip, and a clear refusal of anything damaged."""

import json
import math

import numpy as np
import pytest

from shoplearn import checkpoint
from shoplearn.checkpoint import CheckpointError, dumps, load, loads, save
from shoplearn.training import Settings, start, train


@pytest.fixture
def trainer():
    return train(start(Settings(fee=200, seed=4)), 1234)


def resealed(doc: dict) -> str:
    """The document with its checksum recomputed: tests the checks behind the checksum."""
    doc["sha256"] = checkpoint.hashlib.sha256(checkpoint._canonical(doc["payload"])).hexdigest()
    return json.dumps(doc)


def test_round_trip_is_bit_exact(trainer, tmp_path):
    path = tmp_path / "ck.json"
    save(trainer, path)
    back = load(path)
    assert back.q.tobytes() == trainer.q.tobytes()
    assert back.visits.tobytes() == trainer.visits.tobytes()
    assert (back.state, back.env, back.agent_rng, back.days_trained, back.settings) == (
        trainer.state, trainer.env, trainer.agent_rng, trainer.days_trained, trainer.settings)


def test_resume_from_file_equals_one_run(tmp_path):
    settings = Settings(fee=200, seed=4)
    path = tmp_path / "ck.json"
    save(train(start(settings), 450), path)
    resumed = train(load(path), 550)
    assert resumed.q.tobytes() == train(start(settings), 1000).q.tobytes()


def test_infinite_half_life_survives(tmp_path):
    path = tmp_path / "ck.json"
    save(train(start(Settings(fee=0, seed=0, half_life=math.inf)), 10), path)
    assert math.isinf(load(path).settings.half_life)
    json.loads(path.read_text(), parse_constant=lambda c: pytest.fail(f"non-JSON {c}"))


def test_file_is_strict_json(trainer):
    json.loads(dumps(trainer), parse_constant=lambda c: pytest.fail(f"non-JSON constant {c}"))


def test_save_replaces_atomically_and_leaves_no_temp_files(trainer, tmp_path):
    path = tmp_path / "ck.json"
    save(trainer, path)
    save(train(trainer, 5), path)
    assert load(path).days_trained == 1239
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ck.json"]


def test_failed_save_leaves_old_file(trainer, tmp_path, monkeypatch):
    path = tmp_path / "ck.json"
    save(trainer, path)
    before = path.read_bytes()

    def boom(*_):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(checkpoint.os, "replace", boom)
    with pytest.raises(OSError):
        save(train(trainer, 5), path)
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ck.json"]


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="does not exist"):
        load(tmp_path / "nope.json")


def test_directory_instead_of_file(tmp_path):
    with pytest.raises(CheckpointError):
        load(tmp_path)


@pytest.mark.parametrize("keep", [0, 1, 50, 0.5, 0.99])
def test_truncated_file(trainer, tmp_path, keep):
    text = dumps(trainer)
    cut = int(len(text) * keep) if isinstance(keep, float) else keep
    path = tmp_path / "ck.json"
    path.write_text(text[:cut])
    with pytest.raises(CheckpointError):
        load(path)


def test_binary_garbage(tmp_path):
    path = tmp_path / "ck.json"
    path.write_bytes(b"\x89PNG\r\n\x1a\n\xff\xfe")
    with pytest.raises(CheckpointError):
        load(path)


def test_edited_number_fails_checksum(trainer):
    doc = json.loads(dumps(trainer))
    doc["payload"]["q"][0][0] += 1.0
    with pytest.raises(CheckpointError, match="checksum"):
        loads(json.dumps(doc))


def test_edited_days_fails_checksum(trainer):
    doc = json.loads(dumps(trainer))
    doc["payload"]["days_trained"] = 1
    with pytest.raises(CheckpointError, match="checksum"):
        loads(json.dumps(doc))


@pytest.mark.parametrize("version", [0, 2, "1", None])
def test_unknown_version(trainer, version):
    doc = json.loads(dumps(trainer))
    doc["version"] = version
    with pytest.raises(CheckpointError, match="version"):
        loads(json.dumps(doc))


@pytest.mark.parametrize("text", ["{}", "[]", "42", '{"format": "something-else"}'])
def test_not_a_checkpoint(text):
    with pytest.raises(CheckpointError):
        loads(text)


@pytest.mark.parametrize("edit", [
    lambda p: p["q"].pop(),
    lambda p: p["q"][0].append(0.0),
    lambda p: p["q"][10].__setitem__(5, 1.0),        # illegal order holding a value
    lambda p: p["q"][0].__setitem__(0, None),        # legal order holding -inf
    lambda p: p["visits"][0].__setitem__(0, -1),
    lambda p: p.__setitem__("state", 11),
    lambda p: p.__setitem__("state", 3) if p["state"] != 3 else p.__setitem__("state", 4),
    lambda p: p["env"].__setitem__("day", 101),
    lambda p: p["env"].__setitem__("rng", "nonsense"),
    lambda p: p["agent_rng"].__setitem__("bit_generator", "MT19937"),
    lambda p: p["agent_rng"].__setitem__("state", None),
    lambda p: p["settings"].__setitem__("fee", -5),
    lambda p: p["settings"].__setitem__("alpha", 2.0),
    lambda p: p["settings"].__setitem__("gamma", 0.9),
    lambda p: p["settings"].__setitem__("half_life", "forever"),
    lambda p: p.__setitem__("days_trained", 5),
    lambda p: p.pop("agent_rng"),
])
def test_resealed_but_inconsistent_payload_is_rejected(trainer, edit):
    """Even with a valid checksum, a payload that cannot be a real state is refused."""
    doc = json.loads(dumps(trainer))
    edit(doc["payload"])
    with pytest.raises(CheckpointError):
        loads(resealed(doc))


def test_untouched_resealed_payload_loads(trainer):
    doc = json.loads(dumps(trainer))
    assert np.array_equal(loads(resealed(doc)).q, trainer.q)
