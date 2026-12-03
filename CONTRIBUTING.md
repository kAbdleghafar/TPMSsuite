# Contributing to TPMSsuite

Bug reports, questions and pull requests are welcome.

## Reporting a problem

Open an issue on GitHub with:
* what you ran (the command or a short script);
* what you expected and what happened (the full error message);
* your Python version, operating system and, for GPU runs, the GPU and CuPy version.

## Changing the code

1. Fork the repository and make a branch.
2. Install with the test dependencies: `pip install -e ".[dev]"`.
3. Add or update a test in `tests/` for the change.
4. Run `pytest -q`. GPU tests are skipped without CuPy.
5. If a result in the documentation changes, update the page in `docs/` and say why in the
   pull request.

## Validation results

A change that moves a validated number (`docs/literature_benchmarks.md`,
`docs/process_models.md`, `docs/keyhole.md`, `docs/porosity_maps.md`) must rerun the script that
produced it (`benchmarks/literature/reproduce_v1.sh` lists them) and report the old and new value.

## Licence

Contributions are accepted under the Apache-2.0 licence of the project.
