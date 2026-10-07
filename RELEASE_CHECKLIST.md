# DeadwoodAI Release Checklist

## Scientific freeze

- [ ] Reference validation datasets and expected outputs are identified.
- [ ] `deadwoodai-sam1-v1` behavior is frozen for this release.
- [ ] `deadwoodai-post-v1` behavior is frozen for this release.
- [ ] Full `deadwoodai predict` run succeeds on at least one representative UAV orthomosaic.
- [ ] Candidate masks, selected logs, merged logs, straightened logs, centerlines, distributions, and CWD outputs are manually inspected.
- [ ] Known limitations and failure modes are documented.
- [ ] Any reported accuracy/precision/recall metrics come from an explicit validation dataset, not visual inspection alone.

## Reproducibility

- [ ] `processing_manifest.json` is retained for publication experiments.
- [ ] Model checkpoint verification passes.
- [ ] Input imagery source, GSD, CRS, date/year, and preprocessing are recorded.
- [ ] Hardware, Python, PyTorch, CUDA, DeadwoodAI version, and profile names are recorded.
- [ ] A clean environment can reproduce the reference run.

## Software quality

- [ ] `python -m compileall -q deadwoodai` passes.
- [ ] `python -m pytest -q` passes.
- [ ] `git diff --check` passes.
- [ ] GitHub CI passes on supported Python versions.
- [ ] `python -m build` succeeds.
- [ ] `python -m twine check dist/*` succeeds.
- [ ] Wheel installs into a clean environment and `deadwoodai --help`, `deadwoodai doctor`, and `deadwoodai info --version` work.
- [ ] No model checkpoints, imagery, generated GIS outputs, secrets, credentials, or machine-specific paths are tracked.
- [ ] Git history has been checked for accidentally committed large files or secrets before making the repository public.

## Documentation and citation

- [ ] README installation and CLI examples are copied from tested commands.
- [ ] Method description matches the implemented processing order.
- [ ] `CITATION.cff` author list is final.
- [ ] Manuscript citation/DOI is added when available.
- [ ] Software DOI (for example, a Zenodo release DOI) is added when available.
- [ ] `THIRD_PARTY_NOTICES.md` is reviewed against upstream licenses/terms.
- [ ] `CHANGELOG.md` is final for the release.
- [ ] Version is consistent in package metadata, runtime output, citation metadata, and Git tag.

## GitHub release

- [ ] Release commit is clean and reviewed.
- [ ] Annotated tag is created (for example `v0.1.0`).
- [ ] GitHub release notes are prepared from `CHANGELOG.md`.
- [ ] Source archive/wheel/sdist are attached if desired.
- [ ] DOI archive integration is enabled before or immediately after the first public release if a software DOI is required.
