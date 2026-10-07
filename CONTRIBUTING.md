# Contributing to DeadwoodAI

Thank you for helping improve DeadwoodAI.

## Development setup

Use Python 3.10 or newer. For code, documentation, and non-SAM tests:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest -q
```

SAM inference additionally requires a compatible PyTorch/TorchVision installation and Meta's Segment Anything package. The pinned Conda file under `environment/` is the reference GPU environment used for reproducibility; it is not required for ordinary documentation or unit-test contributions.

## Scientific changes

Changes to reference profiles, geometric filters, object-selection thresholds, derived metrics, or analysis formulas must include:

1. the scientific rationale;
2. a regression test where practical;
3. the dataset/experiment used for validation;
4. an update to `CHANGELOG.md` when behavior changes; and
5. a new profile/version when a change would alter published reference results.

Do not silently change `deadwoodai-sam1-v1` or `deadwoodai-post-v1` after a release that cites those profiles.

## Pull requests

Keep changes focused. Run `python -m compileall -q deadwoodai`, `python -m pytest -q`, and `git diff --check` before opening a pull request. Do not commit imagery, model checkpoints, generated GIS outputs, credentials, or local environment files.
