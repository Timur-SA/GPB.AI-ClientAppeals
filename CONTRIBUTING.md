# Contributing

This document describes the development workflow for the repository: branch
naming, commits, pull requests, and how JIRA tasks are linked to GitHub.

## Requirements

- Python **3.14** (see `.python-version`)
- `uv` (recommended) or `pip` + `venv`
- Optional: Docker / Docker Compose for a full local run

## Local setup

```sh
uv sync --locked --all-extras --dev
```

The full test suite needs the dev dependency group from `pyproject.toml`, which
may be used as:

```sh
uv sync --locked --group dev
# or, without uv, install pytest, ruff, ty manually and run commands from the
# project root with PYTHONPATH=.
```

For API-only local runs the lean dependency set is enough:

```sh
python -m pip install -r requirements-api.txt "pandas>=2.2" "scikit-learn>=1.9.1"
```

Frontend dependencies and tests are described in `frontend/README.md`.

## Branching

- `master` is the integration branch. Do not push directly to it.
- Create a branch from the up-to-date `master`:

```sh
git fetch origin
git switch -c feat/GPB-123-short-description origin/master
```

- Branch prefixes:
  - `feat/` — new functionality
  - `fix/` — bug fixes
  - `chore/` — CI, tooling, docs, refactoring
- Recommended name: `<type>/GPB-<id>-<short-description>` (or another
  descriptive name if the task has no JIRA key yet).
- Keep each pull request focused on a single task. Split large changes into
  smaller PRs where possible.

## Before opening a pull request

All of the following must pass locally:

```sh
python -m pytest -q
ruff check pipeline tests
ruff format --check pipeline tests
ty check
```

For frontend changes also run:

```sh
python -m unittest discover -s frontend/tests -v
```

CI runs the same checks on GitHub Actions:

- `code-quality.yml` — full `pytest`, `ruff check`, `ruff format --check`,
  `ty check`
- `frontend-tests.yml` — frontend contract and workspace tests
- `release-benchmark.yml` — golden and adversarial quality gate

Wait for all workflow checks to finish before requesting review. Do not merge
with failing checks.

## Commits

- Keep commits small and atomic; each commit should describe one logical change.
- Commit message format: `GPB-<id>: <short description>` or
  `[type] <description>` where a JIRA key is not applicable.
- Do not commit secrets, `.env` files, local SQLite databases, trained artifacts
  under `artifacts/`, or generated benchmark outputs unless the task explicitly
  requires them in version control.
- Never use `--no-verify` or bypass hooks.

## Pull requests

Use the pull request template (`.github/pull_request_template.md`). Every PR
must contain:

1. A short description of the change and its motivation.
2. A JIRA link in the form `Closes GPB-XXX` if a JIRA task exists. For a PR
   that closes several tasks, add one `Closes` line per task, for example:

   ```text
   Closes GPB-123
   Closes GPB-456
   ```

   The GitHub–Atlassian integration uses this keyword to link the pull request
   to the task and to move it to the appropriate status when the PR is merged.
   If there is no JIRA task, write `No JIRA`.
3. Test instructions or a checklist of what was checked.
4. For ML changes, before/after metrics from the release benchmark (see below).
5. Risks and backward-compatibility notes.

## Review process

- At least one approval is required before merging.
- Reviewers check correctness, tests, typing, and impact on production paths.
- Address review comments or reply with why a comment is not applicable.
- Re-run the checks after pushing new commits.
- Prefer squash merge or merge commit according to the team policy; the PR
  must have a clean history and a descriptive title.

## ML changes and release benchmark

The release benchmark sends reference cases through the live API and compares
two metrics with `config/release_baseline.json`:

- `golden_macro_f1` — mean macro-F1 across `category`, `subcategory`,
  `complexity`, and `priority` on `data/synthetic_test.csv`;
- `adversarial_decision_accuracy` — the share of adversarial cases in
  `data/adversarial_test.csv` where the API decision matches the expected
  action.

See `docs/release-benchmark.md` for details and `docs/natural-flow-metrics.md`
for the broader natural-flow measurement. If a change affects the classifier,
routing, safety rules, or thresholds, include the measured metrics in the PR
description and recalibrate the baseline in the same PR if the expected quality
level changes.

## Handling task links and closing tasks

- Only a PR that fully resolves a JIRA task may use `Closes GPB-XXX`.
- A PR that only partially addresses a task should reference the task as
  `Relates to GPB-XXX` instead of closing it.
- After a PR is merged, verify that the JIRA task status has transitioned
  correctly; the integration relies on the exact `Closes GPB-XXX` syntax.
