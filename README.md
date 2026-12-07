# shoplearn: the learner that remembers

[![tests](https://github.com/bekarystolkymbai-cmd/lab-08-shoplearn/actions/workflows/tests.yml/badge.svg)](https://github.com/bekarystolkymbai-cmd/lab-08-shoplearn/actions/workflows/tests.yml)

Lab 08 (Reinforcement Learning), CSS4007 Artificial Intelligence, Narxoz University. Author: Tolkymbai Bekarys.

The Q-learning shop of Lab 07, turned into a program. It trains, writes everything it needs to a
checkpoint, and continues in a later session exactly where it stopped: training A days and then
B more days gives the same Q-table, bit for bit, as training A + B days in one go. Earlier days
are never replayed.

The shop, the three routes and the scoring rule are in `lab08_core.py` (supplied, unchanged).
My three functions from Lab 07 are in `shoplearn/learners.py`. The discount factor is
γ = 0.95 everywhere.

## Quick start (from a fresh clone)

You need **Python 3.12** and git. The commands are for macOS/Linux; on Windows use
`py -3.12 -m venv .venv` and `.venv\Scripts\activate`.

```bash
git clone https://github.com/bekarystolkymbai-cmd/lab-08-shoplearn.git
cd lab-08-shoplearn

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# run the tests (about 15 s)
python -m pytest -q
```

Train 1000 days, stop, then continue for 2000 more days in a new session:

```bash
python -m shoplearn train --fee 200 --days 1000 --seed 0 --out ck.json
python -m shoplearn train --fee 200 --days 2000 --seed 0 --resume ck.json --out ck.json
python -m shoplearn evaluate ck.json
```

`evaluate` prints one JSON object (one line; wrapped here):

```json
{"days_trained": 3000, "fee": 200, "seed": 0, "alpha": 0.5, "half_life": 50.0, "epsilon": 0.2,
 "gamma": 0.95, "score": 5432.083278649932, "optimum": 6065.478214693592,
 "regret": 633.39493604366, "policy": [5, 6, 0, 0, 3, 0, 0, 0, 0, 0, 0],
 "q_sha256": "4f2ac755e264f344c307850fb76e1e3117f0dba68d107bd7dea6d772be812180"}
```

Training the 3000 days in one run (`train --fee 200 --days 3000 --seed 0 --out whole.json`)
gives the same `q_sha256`. CI checks this on every push.

Compare the three routes of Lab 07 (seeds 0, 1, 2):

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

## Commands

### `train`

```
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                          [--alpha A] [--half-life H] [--epsilon E]
```

| argument | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee (`order_fixed_cost`) | integer ≥ 0 | required |
| `--days` | days to train in this run | integer ≥ 1 | required |
| `--seed` | seed of the run | integer ≥ 0 | required |
| `--out` | checkpoint to write (may be the `--resume` file) | path | required |
| `--resume` | checkpoint to continue from | path | start fresh |
| `--alpha` | first step size | in (0, 1] | 0.5 |
| `--half-life` | step-size half-life in visits | > 0, `inf` allowed | 50 |
| `--epsilon` | exploration | in [0, 1] | 0.2 |

* Without `--resume` the Q-table is the one `lab08_core.run_q_learning` produces for the same
  fee, seed, days and settings (the tests check this bit for bit).
* With `--resume`, `--fee` and `--seed` are still required and must match the checkpoint.
  `--alpha`, `--half-life` and `--epsilon` may be left out (the saved values apply); if given,
  they must match.

### `evaluate`

```
python -m shoplearn evaluate FILE
```

Prints one JSON object: `days_trained`, `fee`, `seed`, `score` (`score_policy` of the greedy
policy, ties to the smaller order), `optimum` (value iteration with my `bellman_backup`),
`regret = optimum - score`, `policy` (the order for stock 0 … 10), `q_sha256` (SHA-256 of the
11×11 table as little-endian float64, `-inf` on orders that do not fit), and also the saved
`alpha`, `half_life`, `epsilon` and `gamma`.

### `compare`

```
python -m shoplearn compare --fee F --days N --n-seeds K
```

Runs `compare_strategies` (Q-learning gets N days, seeds 0 … K−1, K ≥ 2) and prints
`{"fee", "days", "n_seeds", "optimum", "routes": [...]}`, one entry per route named as in
`Comparison.rows()`. The wall-clock `seconds_per_run` is left out so that the output is
deterministic.

## When something is wrong

A missing, truncated, edited or newer-version checkpoint, an argument that is missing or out
of range, or a resume whose settings do not match the checkpoint: the program prints one line
starting `shoplearn: error:` (or argparse's usage line) on standard error, exits non-zero, shows
no traceback, and does not write `--out`. Exit codes: `1` checkpoint or file problem, `2` bad
command line or settings mismatch.

```console
$ python -m shoplearn train --fee 100 --days 10 --seed 0 --resume ck.json --out ck.json
shoplearn: error: resume does not match the checkpoint: --fee 100 but the checkpoint was trained with fee 200
$ echo $?
2
```

## Repository layout

```
lab08_core.py          the shop, the three routes, the checks (supplied, unchanged)
shoplearn/
  __init__.py          GAMMA = 0.95
  __main__.py          python -m shoplearn
  cli.py               argument parsing, the three commands, error handling
  training.py          Settings, TrainerState, start(), train(): the resumable loop
  checkpoint.py        the JSON checkpoint: save (atomic), load (verified)
  learners.py          bellman_backup, epsilon_greedy, q_update (from Lab 07)
tests/                 pytest: learners, training/resume, checkpoint, command line
.github/workflows/     CI: the tests on Ubuntu and macOS, Python 3.12
DESIGN.md              design notes
requirements.txt       pinned dependencies
pyproject.toml         project metadata and pytest settings
```

Checkpoints are run output and are not committed (see `.gitignore`).
