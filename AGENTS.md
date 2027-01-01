# Repository Guidelines

## Where code is easy to confuse
- `meta_harness` (in `sdk/`) is the public library. `app.meta_harness` (in `backend/`) is backend-internal. Keep the two namespaces distinct.
- `agents/` holds the committed baseline harness. Generated candidates there, and everything in `runs/`, `benchmark-results/`, tool caches and Playwright `test-results/`, are build artifacts and stay untracked.
- Published benchmark evidence is the exception: `benchmarks/results/<experiment-id>/` is committed deliberately.

## Commands
Use `uv` for all Python workflows.

- One test file: `cd backend && uv run pytest tests/test_<feature>.py -q`
- Backend suite: `make test`
- Everything provable without credentials: `make verify` (`bash scripts/verify.sh`). `ONLY=<stage>` runs one stage; `make verify-fast` skips the Docker and dashboard builds.
- Local Postgres: `make postgres`
- Outer loop without live model calls (needs Postgres running): `uv run meta-harness loop --proposer mock --mock-bench --budget 2 --fresh`
- Re-check recordings, no model calls: `uv run meta-harness verify-replay <recordings-dir>`
- Serve the API with `uv run meta-harness serve --port 8000`, not bare `uvicorn app.main:app`. On Windows, uvicorn picks an event loop psycopg can't use, and checkpointing silently degrades to in-memory.
- Acceptance: `bash scripts/demo_acceptance.sh` needs no API key. `bash scripts/live_smoke.sh` needs credentials and prints SKIPPED without them.

These cost real money, so run them only when asked: `uv run meta-harness experiment --candidate <name>` (200 trials) and `uv run meta-harness canonical-experiment`. Adding `--dry-run` to the second prints the plan and cost estimate for free.

## Invariants That Must Not Regress

These were bugs. Each is covered by a test; if you find yourself
weakening one of those tests, fix the root cause instead.

1. **Execution artifacts are thread-scoped.** Everything a running branch
   writes lives under `runs/<run>/threads/<thread_id>/`. Never reintroduce
   a run-level `pending_eval.json`, `frontier_val.json` or
   `evolution_summary.jsonl` — two branches forked from one checkpoint
   reach the same iteration and will overwrite each other.
   (`tests/test_branch_isolation.py`)
2. **A branch benchmarks its own source snapshot**, not the shared
   `agents/<label>.py` a concurrent branch may have rewritten.
   (`tests/test_candidates.py`)
3. **The baseline is benchmarked before the first propose**, so deltas
   compare against a measurement rather than zero.
   (`tests/test_outer.py`)
4. **Unknown is not zero.** An unpriced model yields `cost_usd: None`;
   an unmeasured candidate carries `avg_tokens: None` and cannot dominate
   on the Pareto cost axis. (`tests/test_metrics.py`, `tests/test_frontier.py`)
5. **Mock never mixes with measured.** Every payload carries
   `metrics_source`, and aggregation rejects mismatched rows.
6. **Node side effects are idempotent.** An interrupted LangGraph node is
   re-executed on resume; writes must key on identity rather than append.
   (`tests/test_runs_artifacts.py`)
7. **Holdout tasks never reach the proposer.**
   (`tests/test_holdout_isolation.py`)
8. **The benchmark summary is derived from raw trial rows.** `summarize()`
   takes no target or expected value, and must not gain one.
   (`tests/test_experiment.py`)
9. **Selection cannot see the test.** `pipeline.select_candidate` takes
   the outer loop's terminal state and nothing else, so the final
   experiment's trials cannot influence which candidate they measure.
   (`tests/test_pipeline.py`)
10. **Every crossing into the world goes through `effects`.** A new
    nondeterministic call in an inner-loop node that skips
    `effects.observe` silently breaks exact replay.
    (`tests/test_exact_replay.py`)
11. **Message identity is deterministic and `act` replaces.** Without
    stable ids `add_messages` mints a random UUID per message and no two
    executions produce the same state; without the clear, a trimmed
    trajectory leaves its tail behind. (`tests/test_inner_messages.py`)
12. **Tracking never leaks into core logic.** `tracking.py` is the only
    module that may name `wandb`, tracking is off by default, and it
    never raises into a caller. (`tests/test_tracking.py`)
13. **Task hashes are byte hashes.** `.gitattributes` pins `eval/**`,
    `benchmarks/**` and `agents/**` to LF; without it a Windows checkout
    hashes every frozen task differently from a Linux one.
    (`tests/test_experiment.py`)
14. **Capability evidence is derived, never written.** A claim with no
    supporting artifact reports `UNSUPPORTED`; no pass rate or delta is
    hard-coded. (`tests/test_capability_evidence.py`)
15. **Nothing anywhere states a target.** `summarize()` takes no target
    parameter, `evidence.py` holds no threshold constant, no evidence row
    grades a number against a bar, and no committed task spec declares an
    expected pass rate. An unread expected-outcome field is the most
    dangerous kind: nothing catches a task set being tuned until it
    produces the number that was wanted. (`tests/test_experiment.py`,
    `tests/test_capability_evidence.py`)

## Capabilities and evidence

`docs/CAPABILITIES.md` maps every capability to the code that implements
it and the command that validates it. If you change behaviour a
capability entry depends on, update that document in the same change. Do
not report a quantitative result without a committed artifact under
`benchmarks/results/` that reproduces it.

The capability-evidence document is **generated** by
`uv run meta-harness report capability-evidence` and must never be edited
by hand or committed. Its inputs are the machine-written artifacts in
`docs/evidence/` — also never hand-edited.

Say which "replay" you mean. `replay_recorded_execution` re-runs a
recorded run against its tape and reproduces it exactly with zero model
calls; `meta-harness resume` and forking issue *fresh* model calls and
are not reproducible. Do not describe the second as a replay.

## Style and tests
- No Python formatter or linter is configured. Match the surrounding file, and don't introduce one inside another change.
- Prefer deterministic unit tests. Keep live end-to-end tests for flows that need `ANTHROPIC_API_KEY`.
- A change to eval, sandbox or outer-loop behavior needs pytest coverage.

## Commits and pull requests
- Commit subjects follow `<type>(<scope>): <description>`, for example `fix(branches): fix cancel on recovered branches`.
- PRs state the affected area and the exact verification commands you ran.

### Authorship (mandatory)
- Every commit is authored and committed by the repository owner's configured Git identity. Use the existing local `user.name` and `user.email`, and never rewrite them.
- Commits carry no AI attribution: no `Co-Authored-By:` naming a model or vendor, no `Generated-by:`, `Made-with:` or `AI-generated-by:` trailers, and no "Claude", "Anthropic", "Codex" or similar as author, co-author, committer or contributor.
- After each commit, check it with `git log -1 --format='Author: %an <%ae>%nCommitter: %cn <%ce>%n%B'`.
- This applies to new commits only. Never rewrite historical commits to satisfy it.
