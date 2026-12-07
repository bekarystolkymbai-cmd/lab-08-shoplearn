"""The program as a stranger runs it: ``python -m shoplearn`` in a subprocess."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import lab08_core as core
from shoplearn import GAMMA
from shoplearn.cli import main, q_sha256
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update

ROOT = Path(__file__).resolve().parents[1]


def run(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    env.pop("SHOPLEARN_DEBUG", None)
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)], cwd=cwd,
                          env=env, capture_output=True, text=True, timeout=300)


def ok(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    result = run(*args, cwd=cwd)
    assert result.returncode == 0, result.stderr
    return result


def evaluate(path: Path, cwd: Path) -> dict:
    out = ok("evaluate", path, cwd=cwd).stdout
    assert out.count("\n") == 1, "evaluate must print exactly one JSON object"
    return json.loads(out)


def assert_clean_failure(result: subprocess.CompletedProcess, *words: str) -> None:
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert result.stdout == ""
    assert result.stderr.strip(), "a failure must say what is wrong"
    for word in words:
        assert word in result.stderr


# ----------------------------------------------------------------------------------- happy path


def test_train_then_evaluate_reports_the_contract_keys(tmp_path):
    ok("train", "--fee", 200, "--days", 1500, "--seed", 0, "--out", "ck.json", cwd=tmp_path)
    report = evaluate(Path("ck.json"), tmp_path)
    for key in ("days_trained", "fee", "seed", "score", "optimum", "regret", "policy",
                "q_sha256"):
        assert key in report
    assert (report["days_trained"], report["fee"], report["seed"]) == (1500, 200, 0)
    assert len(report["policy"]) == 11 and all(isinstance(a, int) for a in report["policy"])
    assert all(0 <= a <= 10 - s for s, a in enumerate(report["policy"]))
    assert math.isclose(report["regret"], report["optimum"] - report["score"])
    assert report["regret"] >= -1e-6


def test_evaluate_matches_the_lab08_core_definitions(tmp_path):
    days, seed, fee = 2000, 3, 100
    ok("train", "--fee", fee, "--days", days, "--seed", seed, "--out", "ck.json", cwd=tmp_path)
    report = evaluate(Path("ck.json"), tmp_path)

    params = core.ShopParams(order_fixed_cost=fee)
    seen = {}

    def update(q, *args):
        seen["q"] = q
        q_update(q, *args)

    result = core.run_q_learning(params, GAMMA, days, seed, epsilon_greedy, update)
    q = seen["q"]
    assert report["q_sha256"] == q_sha256(q)
    assert report["q_sha256"] == __import__("hashlib").sha256(
        np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
    assert report["score"] == result.score
    assert report["policy"] == [int(a) for a in result.policy.probs.argmax(axis=1)]
    assert report["optimum"] == core.run_value_iteration(params, GAMMA, bellman_backup).score


@pytest.mark.parametrize("a,b", [(1, 999), (100, 900), (437, 563)])
def test_resume_in_place_equals_one_run(tmp_path, a, b):
    ok("train", "--fee", 200, "--days", a + b, "--seed", 5, "--out", "one.json", cwd=tmp_path)
    ok("train", "--fee", 200, "--days", a, "--seed", 5, "--out", "two.json", cwd=tmp_path)
    ok("train", "--fee", 200, "--days", b, "--seed", 5, "--out", "two.json",
       "--resume", "two.json", cwd=tmp_path)
    one, two = evaluate(Path("one.json"), tmp_path), evaluate(Path("two.json"), tmp_path)
    assert one == two


def test_resume_to_a_new_file_keeps_the_old_one(tmp_path):
    ok("train", "--fee", 0, "--days", 300, "--seed", 1, "--out", "a.json", cwd=tmp_path)
    before = (tmp_path / "a.json").read_bytes()
    ok("train", "--fee", 0, "--days", 300, "--seed", 1, "--resume", "a.json",
       "--out", "b.json", cwd=tmp_path)
    assert (tmp_path / "a.json").read_bytes() == before
    assert evaluate(Path("b.json"), tmp_path)["days_trained"] == 600


def test_resume_with_matching_optional_settings(tmp_path):
    ok("train", "--fee", 10, "--days", 50, "--seed", 2, "--alpha", 0.3, "--half-life", "inf",
       "--epsilon", 0.1, "--out", "ck.json", cwd=tmp_path)
    ok("train", "--fee", 10, "--days", 50, "--seed", 2, "--alpha", "0.30", "--half-life", "inf",
       "--resume", "ck.json", "--out", "ck.json", cwd=tmp_path)
    ok("train", "--fee", 10, "--days", 50, "--seed", 2, "--resume", "ck.json",
       "--out", "ck.json", cwd=tmp_path)
    ok("train", "--fee", 10, "--days", 150, "--seed", 2, "--alpha", 0.3, "--half-life", "inf",
       "--epsilon", 0.1, "--out", "whole.json", cwd=tmp_path)
    assert evaluate(Path("ck.json"), tmp_path) == evaluate(Path("whole.json"), tmp_path)


def test_same_command_same_table(tmp_path):
    for name in ("x.json", "y.json"):
        ok("train", "--fee", 200, "--days", 777, "--seed", 8, "--out", name, cwd=tmp_path)
    assert (tmp_path / "x.json").read_bytes() == (tmp_path / "y.json").read_bytes()


def test_compare_prints_one_json_object_with_three_routes(tmp_path):
    out = ok("compare", "--fee", 200, "--days", 500, "--n-seeds", 2, cwd=tmp_path).stdout
    report = json.loads(out)
    assert (report["fee"], report["days"], report["n_seeds"]) == (200, 500, 2)
    names = [r["route"] for r in report["routes"]]
    assert names == ["order-up-to sweep", "value iteration", "Q-learning"]
    for route in report["routes"]:
        assert {"route", "runs", "regret_mean", "score_sd"} <= set(route)
    assert report["routes"][2]["runs"] == 2
    assert report["routes"][1]["regret_mean"] == 0.0
    assert out == run("compare", "--fee", 200, "--days", 500, "--n-seeds", 2,
                      cwd=tmp_path).stdout, "compare must be deterministic"


# ---------------------------------------------------------------------------------- failures


def make_checkpoint(tmp_path: Path, **extra) -> Path:
    args = ["train", "--fee", 200, "--days", 300, "--seed", 4, "--out", "ck.json"]
    for key, value in extra.items():
        args += [f"--{key.replace('_', '-')}", value]
    ok(*args, cwd=tmp_path)
    return tmp_path / "ck.json"


@pytest.mark.parametrize("args,words", [
    (["train", "--days", 5, "--seed", 0, "--out", "o.json"], ["--fee"]),
    (["train", "--fee", 0, "--seed", 0, "--out", "o.json"], ["--days"]),
    (["train", "--fee", 0, "--days", 5, "--out", "o.json"], ["--seed"]),
    (["train", "--fee", 0, "--days", 5, "--seed", 0], ["--out"]),
    (["train", "--fee", -1, "--days", 5, "--seed", 0, "--out", "o.json"], ["--fee"]),
    (["train", "--fee", "1.5", "--days", 5, "--seed", 0, "--out", "o.json"], ["--fee"]),
    (["train", "--fee", 0, "--days", 0, "--seed", 0, "--out", "o.json"], ["--days"]),
    (["train", "--fee", 0, "--days", 5, "--seed", -3, "--out", "o.json"], ["--seed"]),
    (["train", "--fee", 0, "--days", 5, "--seed", 0, "--out", "o.json", "--alpha", 0],
     ["--alpha"]),
    (["train", "--fee", 0, "--days", 5, "--seed", 0, "--out", "o.json", "--alpha", 1.01],
     ["--alpha"]),
    (["train", "--fee", 0, "--days", 5, "--seed", 0, "--out", "o.json", "--alpha", "nan"],
     ["--alpha"]),
    (["train", "--fee", 0, "--days", 5, "--seed", 0, "--out", "o.json", "--half-life", 0],
     ["--half-life"]),
    (["train", "--fee", 0, "--days", 5, "--seed", 0, "--out", "o.json", "--half-life", -2],
     ["--half-life"]),
    (["train", "--fee", 0, "--days", 5, "--seed", 0, "--out", "o.json", "--epsilon", 1.5],
     ["--epsilon"]),
    (["train", "--fee", 0, "--days", 5, "--seed", 0, "--out", "o.json", "--epsilon", "x"],
     ["--epsilon"]),
    (["compare", "--fee", 0, "--days", 10, "--n-seeds", 1], ["--n-seeds"]),
    (["compare", "--fee", 0, "--n-seeds", 2], ["--days"]),
    (["evaluate"], ["FILE"]),
    ([], []),
    (["fly"], []),
])
def test_bad_arguments(tmp_path, args, words):
    result = run(*args, cwd=tmp_path)
    assert_clean_failure(result, *words)
    assert not (tmp_path / "o.json").exists()


@pytest.mark.parametrize("flags,word", [
    (["--fee", 100, "--seed", 4], "fee"),
    (["--fee", 200, "--seed", 5], "seed"),
    (["--fee", 200, "--seed", 4, "--alpha", 0.4], "--alpha"),
    (["--fee", 200, "--seed", 4, "--half-life", "inf"], "--half-life"),
    (["--fee", 200, "--seed", 4, "--epsilon", 0.3], "--epsilon"),
])
def test_resume_mismatch_is_refused_and_writes_nothing(tmp_path, flags, word):
    ck = make_checkpoint(tmp_path)
    before = ck.read_bytes()
    result = run("train", "--days", 10, *flags, "--resume", "ck.json", "--out", "new.json",
                 cwd=tmp_path)
    assert_clean_failure(result, word)
    assert not (tmp_path / "new.json").exists()
    in_place = run("train", "--days", 10, *flags, "--resume", "ck.json", "--out", "ck.json",
                   cwd=tmp_path)
    assert_clean_failure(in_place, word)
    assert ck.read_bytes() == before


@pytest.mark.parametrize("missing", ["--fee", "--seed"])
def test_resume_still_needs_fee_and_seed(tmp_path, missing):
    make_checkpoint(tmp_path)
    args = {"--fee": "200", "--seed": "4"}
    args.pop(missing)
    flat = [x for pair in args.items() for x in pair]
    result = run("train", "--days", 10, *flat, "--resume", "ck.json", "--out", "new.json",
                 cwd=tmp_path)
    assert_clean_failure(result, missing)
    assert not (tmp_path / "new.json").exists()


def damage_truncate(path: Path) -> None:
    path.write_bytes(path.read_bytes()[: len(path.read_bytes()) // 2])


def damage_edit(path: Path) -> None:
    doc = json.loads(path.read_text())
    doc["payload"]["q"][0][0] = 123.0
    path.write_text(json.dumps(doc))


def damage_version(path: Path) -> None:
    doc = json.loads(path.read_text())
    doc["version"] = 99
    path.write_text(json.dumps(doc))


def damage_empty(path: Path) -> None:
    path.write_bytes(b"")


def damage_delete(path: Path) -> None:
    path.unlink()


@pytest.mark.parametrize("damage,word", [
    (damage_truncate, "JSON"), (damage_edit, "checksum"), (damage_version, "version"),
    (damage_empty, "JSON"), (damage_delete, "does not exist"),
])
def test_bad_checkpoint_for_evaluate_and_resume(tmp_path, damage, word):
    ck = make_checkpoint(tmp_path)
    damage(ck)
    snapshot = ck.read_bytes() if ck.exists() else None
    assert_clean_failure(run("evaluate", "ck.json", cwd=tmp_path), word)
    result = run("train", "--fee", 200, "--seed", 4, "--days", 10, "--resume", "ck.json",
                 "--out", "new.json", cwd=tmp_path)
    assert_clean_failure(result, word)
    assert not (tmp_path / "new.json").exists()
    in_place = run("train", "--fee", 200, "--seed", 4, "--days", 10, "--resume", "ck.json",
                   "--out", "ck.json", cwd=tmp_path)
    assert_clean_failure(in_place, word)
    assert (ck.read_bytes() if ck.exists() else None) == snapshot


def test_unwritable_out_is_a_clean_failure(tmp_path):
    result = run("train", "--fee", 0, "--days", 5, "--seed", 0,
                 "--out", tmp_path / "no" / "such" / "dir" / "ck.json", cwd=tmp_path)
    assert_clean_failure(result, "cannot write")


def test_main_returns_exit_codes_in_process(tmp_path, capsys):
    assert main(["train", "--fee", "0", "--days", "3", "--seed", "0",
                 "--out", str(tmp_path / "ck.json")]) == 0
    assert main(["evaluate", str(tmp_path / "missing.json")]) == 1
    assert main(["train", "--fee", "1", "--days", "3", "--seed", "0",
                 "--resume", str(tmp_path / "ck.json"), "--out", str(tmp_path / "x.json")]) == 2
    assert "Traceback" not in capsys.readouterr().err
