# Contributing

## Branches and pull requests
- `main` changes only through pull requests. Never push to `main` directly, never force-push.
- One branch and one PR per piece of work, named by kind:
  - `repo/...` housekeeping (docs about the repo, test data, tooling)
  - `feature/...` a build step
  - `docs/...` user-facing documentation
- Rebase the branch onto `main` before opening the PR.
- Merge with a merge commit, not squash, so each PR shows as one unit on `main` and its commits keep their messages. The repository allows only merge commits.

## Before every push
```bash
poetry run pytest
poetry run python scripts/check_credentials.py
```
Push only if both pass. The credentials check scans the branch's diff and commit messages for the OpenAI key (its exact value from `.env`, never printed, and anything shaped like an OpenAI key) and fails if `.env` is tracked. Exit 2 means the check could not run, which is not a pass.

## Test data
`data/messy_data.csv` is generated. To change it, edit `scripts/make_messy_data.py` and run it; never edit the CSV by hand. Rerunning without changes gives an identical file.

## Design decisions
When a change sets or drops a design rule, add or update one line in `DECISIONS.md`, with the reason.
