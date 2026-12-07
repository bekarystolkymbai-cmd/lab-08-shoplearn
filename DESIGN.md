# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Q-table (11×11) | Saved; `-inf` cells written as `null` | It is what was learned. Floats are written with Python's shortest round-trip `repr`, so they read back bit for bit. |
| Visit count of every (state, action) pair | Saved | The step size of the next update is `alpha / (1 + visits / half_life)`. Without the counts a resumed run would take the wrong step sizes. |
| Agent's current stock (`state`) | Saved | The next action is chosen in this state. |
| Shop state: stock, day within the 100-day episode, demand RNG | Saved (`InventoryEnv.get_state()`) | The day in the episode says when the calendar resets the shop. The RNG state gives the same next demand. |
| Exploration RNG (`bit_generator.state`, PCG64) | Saved | ε-greedy draws must continue the same stream. That includes the buffered 32-bit half (`has_uint32`, `uinteger`) that `rng.choice` can leave behind. |
| Total days trained | Saved | `evaluate` reports it. A consistency check also uses it: the visits must add up to it. |
| Settings: fee, seed, α, half-life, ε, γ | Saved | They define the run. A resume must not silently change them, so they are compared with the command line. |
| Shop parameters (`ShopParams`) | Recomputed from the fee | Everything else is the lecture shop's default, so the fee is enough. |
| Legality mask | Recomputed (`legal_mask`) | Follows from the capacity. |
| Greedy policy, score | Recomputed by `evaluate` | They are functions of Q. Saving them would let them disagree with Q. |
| Optimum (value iteration) | Recomputed by `evaluate` | Takes about 0.1 s and depends only on the fee. |
| Checksum (SHA-256 of the payload) | Saved | Detects a truncated or hand-edited file. |

**Why not save only fee, seed and days, and replay?** The program is deterministic, so replay
would rebuild the same table. But:

- **Cost grows with the past.** On this machine 100 000 days take 1.39 s from scratch.
  Resuming that checkpoint for 1 more day takes 0.11 s, almost all of it Python start-up. A
  replayed program gets slower every session; a resumed one does not.
- **Replay breaks when anything changes.** The same table needs the same numpy random stream
  and the same floating-point order of operations. If numpy changed its `choice` algorithm,
  or someone fixed a bug in `learners.py`, a replayed run would silently become a different
  run. The checkpoint holds the numbers themselves.
- **The task forbids it.** The point of the lab is that the program remembers.

The checkpoint stays small: 4017 bytes after 3000 days and 4109 bytes after 100 000 days. Only
the digits of the numbers grow.

## 2. Tools and storage

- **Checkpoint format: JSON with a format name, version number and SHA-256 checksum.**
  Alternative: NumPy `.npz` (`np.savez`). `.npz` stores arrays natively, but the RNG states are
  nested dicts with 128-bit integers, which would need pickling or a side file. Pickle can
  execute code when loaded, so I would not want to load it from someone else's folder. JSON
  holds everything in one human-readable file and Python's float `repr` round-trips exactly.
  The only care needed is `-inf` and `inf`, written as `null` and `"inf"` so the file stays
  strict JSON (`allow_nan=False`). The file is written to a temporary file and renamed, so a
  crash never leaves half a checkpoint.
- **Command line library: `argparse` (standard library).** Alternative: `click` or `typer`.
  `argparse` already gives required options, sub-commands, type checking with a clean usage
  message and exit code 2, and adds no dependency to pin. Custom `type=` functions check the
  ranges (α in (0, 1], half-life > 0 or `inf`, NaN rejected), so bad values never reach the
  code.
- **Test tool: `pytest`.** Alternative: `unittest`. `pytest.mark.parametrize` lets one test
  cover many (A, B) splits and many damaged files, and the `tmp_path` and `monkeypatch`
  fixtures keep the checkpoint and command-line tests short. The command-line tests run the
  program in a subprocess, as a stranger or the marking script would.
- **Dependency pinning: `requirements.txt` with exact `==` versions** (numpy 2.5.3, pytest
  9.1.1 and pytest's own dependencies). Alternative: `uv sync` with `uv.lock`. A lock file is
  stronger (hashes, every transitive dependency), but numpy is the only runtime dependency, and
  `pip` plus `venv` come with every Python 3.12, so a stranger needs no extra tool. I checked
  that every pinned version has a Python 3.12 wheel for Linux x86-64 and Apple-silicon macOS.
  The program runs from the repository root without being installed (`python -m shoplearn`), so
  no `-e .` line is needed.
- **CI: GitHub Actions** (`.github/workflows/tests.yml`). Alternative: GitLab CI or CircleCI,
  but the repository lives on GitHub and Actions needs no account or setup. Every push runs on
  Ubuntu, and every pull request also on `macos-latest` (Apple silicon, like the reference
  machine), with Python 3.12 and the pinned dependencies. Pushes skip macOS because free macOS
  runners sometimes waited in the queue until GitHub cancelled the job, which showed a red
  mark although no test had failed. It checks that `lab08_core.py` is the supplied file (SHA-256),
  runs pytest, then smoke-runs the README commands. That includes checking that 1000 + 2000
  resumed days give the same `evaluate` output as 3000 days in one run.

## 3. Failure behaviour

All of these print one line on stderr, exit non-zero, show no traceback and leave `--out`
unwritten. When `--out` is the `--resume` file, that file stays byte-for-byte unchanged.

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint missing | `checkpoint 'x' does not exist`, exit 1 | `test_cli.py::test_bad_checkpoint_for_evaluate_and_resume[damage_delete]`, `test_checkpoint.py::test_missing_file` |
| Checkpoint truncated or empty | `not valid JSON (truncated or damaged?)`, exit 1 | `test_cli.py::…[damage_truncate]`, `…[damage_empty]`, `test_checkpoint.py::test_truncated_file` |
| Checkpoint edited by hand | `checksum mismatch`, exit 1 | `test_cli.py::…[damage_edit]`, `test_checkpoint.py::test_edited_number_fails_checksum` |
| Unknown format version | `checkpoint format version 99 is not supported`, exit 1 | `test_cli.py::…[damage_version]`, `test_checkpoint.py::test_unknown_version` |
| Valid checksum but impossible contents (wrong shape, illegal cell with a value, bad RNG state, visits not adding up, …) | Field-specific message, exit 1 | `test_checkpoint.py::test_resealed_but_inconsistent_payload_is_rejected` (17 cases) |
| Not a checkpoint at all (other JSON, binary file, a directory) | Message, exit 1 | `test_checkpoint.py::test_not_a_checkpoint`, `test_binary_garbage`, `test_directory_instead_of_file` |
| Missing or out-of-range argument (`--fee -1`, `--days 0`, `--alpha 0`, `--half-life -2`, `--epsilon 1.5`, `nan`, `--n-seeds 1`, …) | argparse usage line and reason, exit 2 | `test_cli.py::test_bad_arguments` (20 cases) |
| Resume with a different fee, seed, α, half-life or ε | `resume does not match the checkpoint: …`, exit 2 | `test_cli.py::test_resume_mismatch_is_refused_and_writes_nothing` |
| Resume without `--fee` or `--seed` | argparse: the argument is required, exit 2 | `test_cli.py::test_resume_still_needs_fee_and_seed` |
| `--out` cannot be written (no such folder, disk full) | `cannot write 'x': …`, exit 1; old file kept | `test_cli.py::test_unwritable_out_is_a_clean_failure`, `test_checkpoint.py::test_failed_save_leaves_old_file` |

**One failure not handled: two programs writing the same checkpoint at the same time.** If two
`train --resume ck.json --out ck.json` runs start together, both read the same state and the
second rename wins. One session's days are silently lost, although the file is never corrupt.
Handling it would take a lock: create `ck.json.lock` exclusively (`os.open` with `O_CREAT |
O_EXCL`) before reading, remove it after the rename, and refuse to start while it exists. A
stale-lock rule would also be needed for a run that crashed while holding it.

## 4. AI-use declaration

I used **Claude (Anthropic)**, a coding agent in the Claude app. Working from the lab text and
my Lab 07 repository, it created this repository from the template and wrote all of the files
I added: the `shoplearn` package (`training.py`, `checkpoint.py`, `cli.py`, `__main__.py`,
`__init__.py`), the tests, the CI workflow, `requirements.txt`, `pyproject.toml`, `README.md`
and this `DESIGN.md`. It also measured the numbers quoted here by running the program.

The three learner functions in `shoplearn/learners.py` are the functions from my Lab 07
submission, moved unchanged; only docstrings and type hints were added. `lab08_core.py` is the
supplied file, unchanged.

I reviewed the code, ran the tests and commands myself, and can explain every part.
